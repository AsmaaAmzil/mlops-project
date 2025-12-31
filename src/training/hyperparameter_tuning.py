import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import argparse
from pathlib import Path
from loguru import logger
from tqdm import tqdm
import optuna
from optuna.integration import PyTorchLightningPruningCallback
import json
import numpy as np
from datetime import datetime

from ..models.model import SimpleCNN
from ..data.dataset import get_data_loaders


class Objective:
    """Objective function for Optuna hyperparameter optimization."""
    
    def __init__(self, config, device, trial_dir):
        """Initialize the objective.
        
        Args:
            config (dict): Base configuration
            device (torch.device): Device to use for training
            trial_dir (Path): Directory to save trial results
        """
        self.config = config
        self.device = device
        self.trial_dir = trial_dir
        self.trial_dir.mkdir(parents=True, exist_ok=True)
    
    def __call__(self, trial):
        """Execute a single trial."""
        # Sample hyperparameters
        params = self.sample_hyperparameters(trial)
        
        # Update config with sampled parameters
        trial_config = self.config.copy()
        trial_config['training'].update(params)
        
        # Create trial-specific directories
        trial_log_dir = self.trial_dir / f"trial_{trial.number}"
        trial_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Train model with sampled hyperparameters
        try:
            accuracy = self.train_model(trial_config, trial, trial_log_dir)
            return accuracy
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {str(e)}")
            return 0.0
    
    def sample_hyperparameters(self, trial):
        """Sample hyperparameters for this trial."""
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
            'momentum': trial.suggest_float('momentum', 0.8, 0.99),
            'num_epochs': trial.suggest_int('num_epochs', 10, 50),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
        }
        
        # Architecture-specific parameters
        if trial_config['model']['name'] == 'SimpleCNN':
            params.update({
                'conv_channels': trial.suggest_categorical('conv_channels', [[32, 64], [32, 64, 128], [64, 128, 256]]),
                'fc_hidden_size': trial.suggest_categorical('fc_hidden_size', [256, 512, 1024]),
            })
        
        return params
    
    def train_model(self, config, trial, trial_log_dir):
        """Train model with the given configuration."""
        # Initialize model
        model = self.create_model(config)
        model = model.to(self.device)
        
        # Initialize optimizer
        optimizer = self.create_optimizer(model, config)
        
        # Initialize learning rate scheduler
        scheduler = self.create_scheduler(optimizer, config)
        
        # Initialize loss function
        criterion = nn.CrossEntropyLoss()
        
        # Get data loaders
        train_loader, val_loader, _ = get_data_loaders(
            data_dir=config['data']['data_dir'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            train_split=config['data']['train_split'],
            val_split=config['data']['val_split'],
            test_split=config['data']['test_split'],
            download=config['data']['download'],
            distributed=False,
            rank=0,
            world_size=1
        )
        
        # Training loop
        best_val_accuracy = 0.0
        patience_counter = 0
        max_patience = 10
        
        for epoch in range(config['training']['num_epochs']):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Update metrics
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()
            
            # Validation phase
            val_loss, val_accuracy = self.validate(model, val_loader, criterion, self.device)
            
            # Update learning rate
            scheduler.step()
            
            # Report intermediate result for pruning
            trial.report(val_accuracy, epoch)
            
            # Handle pruning
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
                
                # Save checkpoint
                checkpoint_path = trial_log_dir / 'best_model.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_accuracy': val_accuracy,
                    'config': config,
                }, checkpoint_path)
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= max_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
            
            # Log progress
            if epoch % 5 == 0:
                logger.info(f"Trial {trial.number}, Epoch {epoch}: "
                          f"Val Acc: {val_accuracy:.4f}, "
                          f"Best Val Acc: {best_val_accuracy:.4f}")
        
        # Save trial results
        trial_results = {
            'trial_number': trial.number,
            'best_val_accuracy': best_val_accuracy,
            'hyperparameters': config['training'],
            'epochs_trained': epoch + 1,
        }
        
        with open(trial_log_dir / 'trial_results.json', 'w') as f:
            json.dump(trial_results, f, indent=2)
        
        return best_val_accuracy
    
    def create_model(self, config):
        """Create model based on configuration."""
        if config['model']['name'] == 'SimpleCNN':
            # Get architecture parameters
            conv_channels = config['training'].get('conv_channels', [32, 64])
            fc_hidden_size = config['training'].get('fc_hidden_size', 512)
            dropout_rate = config['training'].get('dropout_rate', 0.5)
            
            return SimpleCNN(
                num_classes=config['model']['num_classes'],
                conv_channels=conv_channels,
                fc_hidden_size=fc_hidden_size,
                dropout_rate=dropout_rate
            )
        else:
            raise ValueError(f"Unknown model: {config['model']['name']}")
    
    def create_optimizer(self, model, config):
        """Create optimizer based on configuration."""
        optimizer_name = config['training'].get('optimizer', 'SGD')
        
        if optimizer_name == 'SGD':
            return optim.SGD(
                model.parameters(),
                lr=config['training']['learning_rate'],
                momentum=config['training']['momentum'],
                weight_decay=config['training']['weight_decay']
            )
        elif optimizer_name == 'Adam':
            return optim.Adam(
                model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        elif optimizer_name == 'AdamW':
            return optim.AdamW(
                model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def create_scheduler(self, optimizer, config):
        """Create learning rate scheduler."""
        scheduler_name = config['training'].get('lr_scheduler', 'StepLR')
        
        if scheduler_name == 'StepLR':
            return optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config['training'].get('lr_step_size', 10),
                gamma=config['training'].get('lr_gamma', 0.1)
            )
        elif scheduler_name == 'CosineAnnealingLR':
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config['training']['num_epochs']
            )
        elif scheduler_name == 'ReduceLROnPlateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=5
            )
        else:
            return optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    def validate(self, model, val_loader, criterion, device):
        """Validate the model."""
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return val_loss / len(val_loader), 100. * correct / total


def run_hyperparameter_tuning(config, n_trials=100, timeout=None, study_name=None):
    """Run hyperparameter optimization with Optuna."""
    # Set up device
    device = torch.device('cpu')  # Force CPU for this example
    
    # Create study directory
    study_dir = Path('optuna_studies')
    study_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up study name
    if study_name is None:
        study_name = f"study_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Create or load study
    study_path = study_dir / f"{study_name}.db"
    
    # Set up sampler and pruner
    sampler = optuna.samplers.TPESampler(
        seed=config['training']['seed'],
        n_startup_trials=10,
        n_ei_candidates=24
    )
    
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=5,
        interval_steps=1
    )
    
    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        pruner=pruner,
        study_name=study_name,
        storage=f'sqlite:///{study_path}',
        load_if_exists=True
    )
    
    # Create objective
    trial_dir = study_dir / study_name
    objective = Objective(config, device, trial_dir)
    
    # Optimize
    logger.info(f"Starting hyperparameter optimization with {n_trials} trials...")
    logger.info(f"Study name: {study_name}")
    logger.info(f"Study storage: {study_path}")
    
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True
    )
    
    # Save results
    results = {
        'study_name': study_name,
        'n_trials': len(study.trials),
        'best_trial': {
            'number': study.best_trial.number,
            'value': study.best_trial.value,
            'params': study.best_trial.params,
        },
        'best_params': study.best_params,
        'best_value': study.best_value
    }
    
    results_path = trial_dir / 'study_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Log results
    logger.info("\n" + "="*80)
    logger.info("Hyperparameter optimization completed!")
    logger.info("="*80)
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value (validation accuracy): {study.best_value:.4f}")
    logger.info(f"Best parameters: {study.best_params}")
    logger.info(f"Results saved to: {results_path}")
    logger.info("="*80)
    
    return study


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Hyperparameter tuning with Optuna')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of trials')
    parser.add_argument('--timeout', type=int, default=None,
                        help='Timeout in seconds')
    parser.add_argument('--study-name', type=str, default=None,
                        help='Study name')
    parser.add_argument('--resume', action='store_true',
                        help='Resume existing study')
    return parser.parse_args()


if __name__ == '__main__':
    # Parse arguments
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Run hyperparameter tuning
    study = run_hyperparameter_tuning(
        config=config,
        n_trials=args.n_trials,
        timeout=args.timeout,
        study_name=args.study_name
    )
    
    logger.info("Hyperparameter tuning completed successfully!")
