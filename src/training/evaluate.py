import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from loguru import logger
import mlflow
import wandb
import sys

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from ..models.model import get_model
from ..data.dataset import get_data_loaders


def setup_distributed(rank, world_size, backend='nccl'):
    """Initialize distributed training."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12345'
    
    # Initialize the process group
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size
    )


def cleanup_distributed():
    """Clean up distributed training."""
    dist.destroy_process_group()


class Evaluator:
    """Class for evaluating a model on test data."""
    
    def __init__(self, config, model, device, rank=0, world_size=1, test_data_path: str = None):
        """Initialize the evaluator.
        
        Args:
            config (dict): Configuration dictionary
            model (nn.Module): Model to evaluate
            device (torch.device): Device to use for evaluation
            rank (int): Process rank for distributed evaluation
            world_size (int): Number of processes for distributed evaluation
        """
        self.config = config
        self.model = model
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.is_master = (rank == 0)
        self.test_data_path = test_data_path
        
        # Create output directories
        self.output_dir = Path(config.get('logging', {}).get('output_dir', 'output'))
        self.metrics_dir = self.output_dir / 'metrics'
        self.plots_dir = self.output_dir / 'plots'
        
        if self.is_master:
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metrics
        self.metrics = {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'loss': 0.0
        }
        
        # Initialize data loaders
        self.test_loader = self._get_data_loader()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Setup logging
        self._setup_logging()
    
    def _get_data_loader(self):
        """Get data loader for evaluation."""
        # If a serialized test dataset is provided, load it directly
        if self.test_data_path is not None and Path(self.test_data_path).exists():
            import torch
            dataset = torch.load(self.test_data_path, map_location='cpu')
            return DataLoader(
                dataset,
                batch_size=self.config.get('data', {}).get('batch_size', 64),
                shuffle=False,
                num_workers=self.config.get('data', {}).get('num_workers', 0)
            )
        # Otherwise, create from standard loaders
        _, _, test_loader = get_data_loaders(
            data_dir=self.config.get('data', {}).get('data_dir', 'data/raw'),
            batch_size=self.config.get('data', {}).get('batch_size', 64),
            num_workers=self.config.get('data', {}).get('num_workers', 0),
            train_split=0.0,  # No training data
            val_split=0.0,    # No validation data
            test_split=1.0,   # All data for testing
            download=self.config.get('data', {}).get('download', True),
            distributed=(self.world_size > 1),
            rank=self.rank,
            world_size=self.world_size,
            dataset_name=self.config.get('data', {}).get('dataset_name', 'CIFAR10')
        )
        return test_loader
    
    def _setup_logging(self):
        """Setup logging for evaluation."""
        if not self.is_master:
            return
        
        logging_cfg = self.config.get('logging', {})
        log_level = logging_cfg.get('level', 'INFO')
        log_format = logging_cfg.get('format', '{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}')
        
        # Log to console
        logger.remove()
        logger.add(
            lambda msg: tqdm.write(msg, end=""),
            level=log_level,
            format=log_format
        )
        
        # Log to file
        # On Windows, loguru file sinks can keep file handles open longer than expected.
        # During pytest, temporary directories may be cleaned up while sinks are open,
        # resulting in WinError 32. Skip file logging in that context.
        if 'pytest' not in sys.modules and os.environ.get('PYTEST_CURRENT_TEST') is None:
            log_file = self.output_dir / 'evaluation.log'
            logger.add(
                log_file,
                level=log_level,
                format=log_format
            )
        
        logger.info(f"Starting evaluation with config: {self.config}")
    
    def evaluate(self):
        """Evaluate the model on the test set."""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_loss = 0.0
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(tqdm(
                self.test_loader,
                desc="Evaluating",
                disable=not self.is_master,
                position=0,
                leave=True
            )):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                # Get predictions
                _, preds = torch.max(outputs, 1)
                
                # Update metrics
                total_loss += loss.item() * inputs.size(0)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
        
        # Concatenate all predictions and targets
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_preds, all_targets, total_loss / len(self.test_loader.dataset))
        
        # Log metrics
        if self.is_master:
            self._log_metrics(metrics, all_preds, all_targets)
        
        return metrics
    
    def _calculate_metrics(self, preds, targets, avg_loss):
        """Calculate evaluation metrics."""
        accuracy = accuracy_score(targets, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, preds, average='weighted', zero_division=0
        )
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'loss': float(avg_loss)
        }
    
    def _log_metrics(self, metrics, preds, targets):
        """Log evaluation metrics."""
        # Log to console
        logger.info("\n" + "=" * 80)
        logger.info("Evaluation Results:")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1']:.4f}")
        logger.info(f"Loss: {metrics['loss']:.4f}")
        logger.info("=" * 80 + "\n")
        
        # Log classification report
        class_report = classification_report(
            targets, preds, target_names=self.test_loader.dataset.classes,
            output_dict=True
        )
        logger.info("\nClassification Report:")
        logger.info(classification_report(
            targets, preds, target_names=self.test_loader.dataset.classes
        ))
        
        # Save metrics to file
        metrics_file = self.metrics_dir / 'evaluation_metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump({
                'metrics': metrics,
                'classification_report': class_report,
                'config': self.config
            }, f, indent=2)
        
        tracking_cfg = self.config.get('tracking', {})
        logging_cfg = self.config.get('logging', {})
        use_wandb = tracking_cfg.get('use_wandb', logging_cfg.get('use_wandb', False))
        use_mlflow = tracking_cfg.get('use_mlflow', logging_cfg.get('use_mlflow', False))

        # Log to W&B
        if use_wandb and wandb.run is not None:
            wandb.log({
                'eval/accuracy': metrics['accuracy'],
                'eval/precision': metrics['precision'],
                'eval/recall': metrics['recall'],
                'eval/f1': metrics['f1'],
                'eval/loss': metrics['loss']
            })
            
            # Log classification report as a table
            wandb.log({
                'classification_report': wandb.Table(
                    columns=['class', 'precision', 'recall', 'f1-score', 'support'],
                    data=[
                        [k] + [v['precision'], v['recall'], v['f1-score'], v['support']]
                        for k, v in class_report.items() 
                        if isinstance(v, dict)
                    ]
                )
            })
        
        # Log to MLflow
        if use_mlflow:
            mlflow.log_metrics({
                'eval_accuracy': metrics['accuracy'],
                'eval_precision': metrics['precision'],
                'eval_recall': metrics['recall'],
                'eval_f1': metrics['f1'],
                'eval_loss': metrics['loss']
            })
            
            # Log classification report as a text file
            with open(self.metrics_dir / 'classification_report.txt', 'w') as f:
                f.write(classification_report(
                    targets, preds, 
                    target_names=self.test_loader.dataset.classes
                ))
            
            mlflow.log_artifact(str(self.metrics_dir / 'classification_report.txt'))
        
        # Plot confusion matrix
        self._plot_confusion_matrix(
            targets, preds, 
            class_names=self.test_loader.dataset.classes
        )
    
    def _plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save the plot
        plot_path = self.plots_dir / 'confusion_matrix.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        tracking_cfg = self.config.get('tracking', {})
        logging_cfg = self.config.get('logging', {})
        use_wandb = tracking_cfg.get('use_wandb', logging_cfg.get('use_wandb', False))
        use_mlflow = tracking_cfg.get('use_mlflow', logging_cfg.get('use_mlflow', False))

        # Log to W&B
        if use_wandb and wandb.run is not None:
            wandb.log({"confusion_matrix": wandb.Image(str(plot_path))})
        
        # Log to MLflow
        if use_mlflow:
            mlflow.log_artifact(str(plot_path))


def load_model(model_path, config, device):
    """Load a trained model from checkpoint."""
    # Initialize model
    num_classes = config.get('model', {}).get('num_classes', 10)
    # get_model() in src.models.model expects num_classes (int), not a config dict
    model = get_model(num_classes=num_classes, device=str(device))
    
    # Load checkpoint
    if os.path.isfile(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'state_dict' in checkpoint:
            # Load state dict with proper handling of DataParallel/DDP
            state_dict = checkpoint['state_dict']
            
            # Handle DataParallel/DDP wrapper
            if all(k.startswith('module.') for k in state_dict.keys()):
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
            model.load_state_dict(state_dict)
        else:
            # Directly load model
            model.load_state_dict(checkpoint)
        
        logger.info(f"Loaded model from {model_path}")
    else:
        raise FileNotFoundError(f"No checkpoint found at {model_path}")
    
    return model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate a trained model')
    
    # Model arguments
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Optional override for evaluation output directory')
    parser.add_argument('--test-data-path', type=str, default=None,
                        help='Optional path to a serialized test dataset (.pt)')
    
    # Distributed training arguments
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='Local rank for distributed training')
    
    return parser.parse_args()


def main():
    # Parse arguments
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    # Apply optional output dir override
    if args.output_dir:
        config.setdefault('logging', {})
        config['logging']['output_dir'] = args.output_dir
    
    # Initialize distributed training
    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])
    
    world_size = 1
    rank = 0
    
    if args.local_rank != -1:
        world_size = int(os.environ.get('WORLD_SIZE', 1))
        rank = args.local_rank
        
        # Initialize distributed processing
        setup_distributed(rank, world_size)
        
        # Set device
        device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
        torch.cuda.set_device(device)
    else:
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Set random seed for reproducibility
    torch.manual_seed(config['training']['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['training']['seed'])
    
    # Initialize tracking
    if rank == 0:
        tracking_cfg = config.get('tracking', {})
        logging_cfg = config.get('logging', {})
        use_wandb = tracking_cfg.get('use_wandb', logging_cfg.get('use_wandb', False))
        use_mlflow = tracking_cfg.get('use_mlflow', logging_cfg.get('use_mlflow', False))

        # Map commonly expected tracking fields if not provided
        wandb_project = tracking_cfg.get('wandb_project', logging_cfg.get('experiment_name', 'experiment'))

        # Initialize W&B
        if use_wandb:
            wandb.init(
                project=wandb_project,
                entity=tracking_cfg.get('wandb_entity'),
                config=config,
                name=f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
        
        # Initialize MLflow
        if use_mlflow:
            mlflow_uri = tracking_cfg.get('mlflow_tracking_uri')
            if mlflow_uri:
                mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(tracking_cfg.get('experiment_name', logging_cfg.get('experiment_name', 'default')))
            mlflow.start_run()
            mlflow.log_params(flatten_dict(config))
    
    try:
        # Load model
        model = load_model(args.model_path, config, device)
        model = model.to(device)
        
        # Wrap model with DDP if using distributed training
        if args.local_rank != -1:
            model = DDP(model, device_ids=[rank])
        
        # Initialize evaluator
        evaluator = Evaluator(
            config=config,
            model=model,
            device=device,
            rank=rank,
            world_size=world_size,
            test_data_path=args.test_data_path
        )
        
        # Run evaluation
        metrics = evaluator.evaluate()
        
        if rank == 0:
            logger.info("Evaluation completed successfully!")
    
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        raise e
    
    finally:
        # Clean up distributed training
        if args.local_rank != -1:
            cleanup_distributed()
        
        # End tracking
        if rank == 0:
            tracking_cfg = config.get('tracking', {})
            logging_cfg = config.get('logging', {})
            use_wandb = tracking_cfg.get('use_wandb', logging_cfg.get('use_wandb', False))
            use_mlflow = tracking_cfg.get('use_mlflow', logging_cfg.get('use_mlflow', False))

            if use_wandb and wandb.run is not None:
                wandb.finish()
            
            if use_mlflow:
                mlflow.end_run()


def flatten_dict(d, parent_key='', sep='_'):
    """Flatten a nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


if __name__ == '__main__':
    main()
