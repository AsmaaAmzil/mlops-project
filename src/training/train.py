import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml
import argparse
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import wandb
import mlflow

from ..models.model import SimpleCNN  # We'll create this next
from ..data.dataset import get_data_loaders  # We'll create this next


def _sanitize_for_checkpoint(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_checkpoint(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        converted = [_sanitize_for_checkpoint(v) for v in obj]
        return type(obj)(converted)
    return obj

def setup(rank, world_size):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12345'
    
    # Initialize the process group
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    """Clean up distributed processes."""
    dist.destroy_process_group()

class Trainer:
    def __init__(self, config, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.config = config
        self.is_master = (rank == 0)
        
        # Set up device
        self.device = torch.device(
            f"cuda:{rank}" if torch.cuda.is_available() and config['training']['device'] == 'cuda' 
            else "cpu"
        )
        
        # Initialize model
        self.model = self._init_model()
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        learning_rate = float(config['training']['learning_rate'])
        momentum = float(config['training']['momentum'])
        weight_decay = float(config['training']['weight_decay'])
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=30, 
            gamma=0.1
        )
        
        # Data loaders
        self.train_loader, self.val_loader, self.test_loader = self._get_data_loaders()
        
        # Setup logging
        self._setup_logging()
    
    def _init_model(self):
        """Initialize the model and wrap with DDP if distributed."""
        model = SimpleCNN(num_classes=self.config['model']['num_classes'])
        model = model.to(self.device)
        
        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            model = DDP(model, device_ids=[self.rank] if torch.cuda.is_available() else None)
        
        return model
    
    def _get_data_loaders(self):
        """Get data loaders for training, validation, and testing."""
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=self.config['data']['data_dir'],
            batch_size=self.config['training']['batch_size'],
            num_workers=self.config['training']['num_workers'],
            train_split=self.config['data']['train_split'],
            val_split=self.config['data']['val_split'],
            test_split=self.config['data']['test_split'],
            download=self.config['data']['download'],
            distributed=(self.world_size > 1),
            rank=self.rank,
            world_size=self.world_size
        )
        return train_loader, val_loader, test_loader
    
    def _setup_logging(self):
        """Set up logging with Weights & Biases and MLflow."""
        if not self.is_master:
            return
            
        # Create directories
        os.makedirs(self.config['logging']['log_dir'], exist_ok=True)
        os.makedirs(self.config['logging']['checkpoint_dir'], exist_ok=True)
        
        # Initialize Weights & Biases
        if self.config['logging']['use_wandb']:
            wandb.init(
                project=self.config['logging']['experiment_name'],
                config=self.config
            )
        
        # Initialize MLflow
        if self.config['logging']['use_mlflow']:
            mlflow.set_experiment(self.config['logging']['experiment_name'])
            mlflow.start_run()
            mlflow.log_params(self.config)
    
    def train_epoch(self, epoch):
        """Train the model for one epoch."""
        self.model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        if self.is_master:
            pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}: Train')
        else:
            pbar = self.train_loader
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            # Backward pass and optimize
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if self.is_master and batch_idx % self.config['training']['log_interval'] == 0:
                acc = 100. * correct / total
                pbar.set_postfix(loss=loss.item(), acc=acc)
                
                if self.config['logging']['use_wandb']:
                    wandb.log({
                        'train/loss': loss.item(),
                        'train/acc': acc,
                        'epoch': epoch,
                        'batch': batch_idx
                    })
        
        # Log epoch metrics
        if self.is_master:
            avg_loss = train_loss / len(self.train_loader)
            avg_acc = 100. * correct / total
            
            logger.info(f'Epoch {epoch} - Train Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%')
            
            if self.config['logging']['use_mlflow']:
                mlflow.log_metrics({
                    'train_loss': avg_loss,
                    'train_acc': avg_acc
                }, step=epoch)
    
    def validate(self, epoch):
        """Validate the model."""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(tqdm(self.val_loader, desc=f'Epoch {epoch}: Val')):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        # Log validation metrics
        if self.is_master:
            avg_loss = val_loss / len(self.val_loader)
            avg_acc = 100. * correct / total
            
            logger.info(f'Epoch {epoch} - Val Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%')
            
            if self.config['logging']['use_wandb']:
                wandb.log({
                    'val/loss': avg_loss,
                    'val/acc': avg_acc,
                    'epoch': epoch
                })
            
            if self.config['logging']['use_mlflow']:
                mlflow.log_metrics({
                    'val_loss': avg_loss,
                    'val_acc': avg_acc
                }, step=epoch)
            
            return avg_loss, avg_acc
        
        return None, None
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        if not self.is_master:
            return
            
        state = {
            'epoch': epoch,
            'state_dict': self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'config': _sanitize_for_checkpoint(self.config)
        }
        
        # Save checkpoint
        checkpoint_dir = Path(self.config['logging']['checkpoint_dir'])
        checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(state, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = checkpoint_dir / 'model_best.pth'
            torch.save(state, best_path)
            logger.info(f'Saved best model to {best_path}')
        
        logger.info(f'Saved checkpoint to {checkpoint_path}')
        
        # Log to MLflow
        if self.config['logging']['use_mlflow']:
            mlflow.pytorch.log_model(
                self.model.module if hasattr(self.model, 'module') else self.model,
                'model',
                registered_model_name=f"{self.config['logging']['experiment_name']}_model"
            )
    
    def train(self):
        """Main training loop."""
        best_acc = 0.0
        
        for epoch in range(self.config['training']['num_epochs']):
            # Train for one epoch
            self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate(epoch)
            
            # Step the learning rate scheduler
            self.scheduler.step()
            
            # Save checkpoint
            if self.is_master:
                is_best = val_acc > best_acc if val_acc is not None else False
                if is_best:
                    best_acc = val_acc
                
                # Save checkpoint
                if (epoch + 1) % self.config['logging']['checkpoint_interval'] == 0:
                    self.save_checkpoint(epoch, is_best)
        
        # Final save
        if self.is_master:
            self.save_checkpoint(self.config['training']['num_epochs'] - 1)
            
            # Close loggers
            if self.config['logging']['use_wandb']:
                wandb.finish()
            
            if self.config['logging']['use_mlflow']:
                mlflow.end_run()

def main_worker(rank, world_size, config):
    """Worker function for distributed training."""
    # Initialize distributed training
    if world_size > 1:
        setup(rank, world_size)
    
    try:
        # Create trainer
        trainer = Trainer(config, rank, world_size)
        
        # Train the model
        trainer.train()
        
    except Exception as e:
        logger.error(f"Error in worker {rank}: {str(e)}")
        raise e
    
    finally:
        # Clean up distributed training
        if world_size > 1:
            cleanup()

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Distributed PyTorch Training')
    parser.add_argument('--config', type=str, default='config/params.yaml',
                        help='Path to config file')
    parser.add_argument('--world-size', type=int, default=1,
                        help='Number of processes for distributed training')
    parser.add_argument('--dist-url', type=str, default='tcp://127.0.0.1:12345',
                        help='URL used to set up distributed training')
    parser.add_argument('--dist-backend', type=str, default='nccl',
                        choices=['nccl', 'gloo'],
                        help='Distributed backend')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU mode')
    parser.add_argument('--num-epochs', type=int, default=None,
                        help='Override number of epochs in config')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size in config')
    parser.add_argument('--checkpoint-dir', type=str, default=None,
                        help='Override checkpoint directory')
    return parser.parse_args()

if __name__ == '__main__':
    # Parse command line arguments
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    if args.cpu:
        config['training']['device'] = 'cpu'
        args.dist_backend = 'gloo'  # gloo is better for CPU
    
    config['distributed']['backend'] = args.dist_backend
    config['distributed']['dist_url'] = args.dist_url
    # Optional CLI overrides
    if args.num_epochs is not None:
        config.setdefault('training', {})
        config['training']['num_epochs'] = args.num_epochs
    if args.batch_size is not None:
        config.setdefault('training', {})
        config['training']['batch_size'] = args.batch_size
    if args.checkpoint_dir is not None:
        config.setdefault('logging', {})
        config['logging']['checkpoint_dir'] = args.checkpoint_dir
    
    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = args.dist_url.split('://')[1].split(':')[0]
    os.environ['MASTER_PORT'] = args.dist_url.split(':')[-1]
    
    # Set CUDA_VISIBLE_DEVICES
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, range(torch.cuda.device_count())))
    
    # Print config
    logger.info(f"Using config: {config}")
    
    # Determine number of GPUs to use
    if torch.cuda.is_available() and not args.cpu:
        world_size = min(args.world_size, torch.cuda.device_count())
        if world_size > 1:
            logger.info(f"Using {world_size} GPUs for distributed training")
            mp.spawn(
                main_worker,
                args=(world_size, config),
                nprocs=world_size,
                join=True
            )
        else:
            logger.info("Using single GPU")
            main_worker(0, 1, config)
    else:
        logger.info("Using CPU")
        args.dist_backend = 'gloo'  # gloo is better for CPU
        if args.world_size > 1:
            mp.spawn(
                main_worker,
                args=(args.world_size, config),
                nprocs=args.world_size,
                join=True
            )
        else:
            main_worker(0, 1, config)
