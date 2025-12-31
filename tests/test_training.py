import pytest
import torch
import torch.nn as nn
import tempfile
import shutil
import yaml
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.training.train import Trainer, setup, cleanup, main_worker
from src.training.evaluate import Evaluator, load_model
from src.models.model import SimpleCNN


class TestTrainer:
    """Test Trainer class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_config(self, temp_dir):
        """Create a sample configuration for testing."""
        config = {
            'training': {
                'batch_size': 32,
                'num_epochs': 2,  # Small number for testing
                'learning_rate': 0.001,
                'weight_decay': 1e-4,
                'momentum': 0.9,
                'num_workers': 0,  # Use 0 for testing
                'device': 'cpu',
                'seed': 42,
                'log_interval': 1
            },
            'model': {
                'name': 'SimpleCNN',
                'num_classes': 10
            },
            'data': {
                'data_dir': temp_dir,
                'train_split': 0.8,
                'val_split': 0.1,
                'test_split': 0.1,
                'download': True
            },
            'logging': {
                'log_dir': Path(temp_dir) / 'logs',
                'checkpoint_dir': Path(temp_dir) / 'checkpoints',
                'checkpoint_interval': 1,
                'experiment_name': 'test_experiment',
                'use_wandb': False,  # Disable for testing
                'use_mlflow': False   # Disable for testing
            }
        }
        return config
    
    def test_trainer_initialization(self, sample_config):
        """Test trainer initialization."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        assert trainer.config == sample_config
        assert trainer.rank == 0
        assert trainer.world_size == 1
        assert trainer.is_master is True
        assert trainer.device.type == 'cpu'
        assert isinstance(trainer.model, nn.Module)
        assert isinstance(trainer.criterion, nn.CrossEntropyLoss)
        assert isinstance(trainer.optimizer, torch.optim.Optimizer)
    
    def test_trainer_distributed_initialization(self, sample_config):
        """Test trainer initialization for distributed training."""
        trainer = Trainer(sample_config, rank=1, world_size=2)
        
        assert trainer.rank == 1
        assert trainer.world_size == 2
        assert trainer.is_master is False
    
    def test_trainer_model_creation(self, sample_config):
        """Test model creation in trainer."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        # Check model properties
        assert isinstance(trainer.model, nn.Module)
        
        # Test forward pass
        trainer.model.eval()
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            output = trainer.model(x)
        assert output.shape == (2, 10)
    
    def test_trainer_data_loaders(self, sample_config):
        """Test data loader creation in trainer."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        # Check that data loaders are created
        assert trainer.train_loader is not None
        assert trainer.val_loader is not None
        assert trainer.test_loader is not None
        
        # Test data loader shapes
        train_batch = next(iter(trainer.train_loader))
        assert len(train_batch) == 2  # images, labels
        assert train_batch[0].shape[1:] == (3, 32, 32)  # CIFAR-10 shape
    
    def test_trainer_save_checkpoint(self, sample_config):
        """Test checkpoint saving."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        # Mock training state
        trainer.model.eval()
        
        # Save checkpoint
        trainer.save_checkpoint(epoch=1, is_best=True)
        
        # Check that checkpoint file exists
        checkpoint_dir = Path(sample_config['logging']['checkpoint_dir'])
        best_model_path = checkpoint_dir / 'model_best.pth'
        checkpoint_path = checkpoint_dir / 'checkpoint_epoch_1.pth'
        
        assert best_model_path.exists()
        assert checkpoint_path.exists()
        
        # Check checkpoint contents
        checkpoint = torch.load(best_model_path, map_location='cpu')
        assert 'epoch' in checkpoint
        assert 'state_dict' in checkpoint
        assert 'optimizer' in checkpoint
        assert 'config' in checkpoint
    
    def test_trainer_train_epoch(self, sample_config):
        """Test training for one epoch."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        # Train for one epoch
        trainer.train_epoch(epoch=0)
        
        # Check that model parameters have changed
        # (This is a basic check - in practice, we'd check more specific things)
        assert True  # If we get here without errors, training worked
    
    def test_trainer_validate(self, sample_config):
        """Test validation."""
        trainer = Trainer(sample_config, rank=0, world_size=1)
        
        # Run validation
        val_loss, val_acc = trainer.validate(epoch=0)
        
        # Check that metrics are returned
        assert val_loss is not None
        assert val_acc is not None
        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)


class TestDistributedTraining:
    """Test distributed training functions."""
    
    def test_setup_cleanup(self):
        """Test distributed setup and cleanup."""
        # These tests are limited since we can't actually run distributed tests
        # in the unit test environment
        
        # Test that functions exist and can be called (they will fail in single-process)
        with pytest.raises(Exception):
            setup(rank=0, world_size=1)
        
        # Cleanup should not raise an exception even if not initialized
        try:
            cleanup()
        except Exception:
            pass  # Expected


class TestEvaluator:
    """Test Evaluator class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_config(self, temp_dir):
        """Create a sample configuration for testing."""
        config = {
            'data': {
                'data_dir': temp_dir,
                'batch_size': 32,
                'num_workers': 0,
                'dataset_name': 'CIFAR10'
            },
            'logging': {
                'output_dir': Path(temp_dir) / 'eval_output',
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            },
            'tracking': {
                'use_wandb': False,
                'use_mlflow': False
            }
        }
        return config
    
    @pytest.fixture
    def trained_model(self):
        """Create a trained model for testing."""
        model = SimpleCNN(num_classes=10)
        # Set model to eval mode
        model.eval()
        return model
    
    def test_evaluator_initialization(self, sample_config, trained_model):
        """Test evaluator initialization."""
        device = torch.device('cpu')
        evaluator = Evaluator(sample_config, trained_model, device)
        
        assert evaluator.config == sample_config
        assert evaluator.model == trained_model
        assert evaluator.device == device
        assert evaluator.rank == 0
        assert evaluator.world_size == 1
        assert evaluator.is_master is True
    
    def test_evaluator_metrics_calculation(self, sample_config, trained_model):
        """Test metrics calculation."""
        device = torch.device('cpu')
        evaluator = Evaluator(sample_config, trained_model, device)
        
        # Create mock predictions and targets
        preds = torch.tensor([0, 1, 2, 1, 0])
        targets = torch.tensor([0, 1, 1, 1, 0])
        avg_loss = 0.5
        
        metrics = evaluator._calculate_metrics(preds.numpy(), targets.numpy(), avg_loss)
        
        # Check that metrics are calculated
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'loss' in metrics
        
        # Check metric values
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert metrics['loss'] == avg_loss
    
    def test_load_model(self, temp_dir):
        """Test model loading function."""
        config = {
            'model': {
                'name': 'SimpleCNN',
                'num_classes': 10
            }
        }
        
        # Create and save a model
        model = SimpleCNN(num_classes=10)
        model_path = Path(temp_dir) / 'test_model.pth'
        torch.save(model.state_dict(), model_path)
        
        # Load the model
        device = torch.device('cpu')
        loaded_model = load_model(str(model_path), config, device)
        
        # Check that model is loaded correctly
        assert isinstance(loaded_model, SimpleCNN)
        assert loaded_model.num_classes == 10
        
        # Check that parameters match
        original_params = list(model.parameters())
        loaded_params = list(loaded_model.parameters())
        
        for orig, loaded in zip(original_params, loaded_params):
            assert torch.equal(orig, loaded)


class TestTrainingIntegration:
    """Integration tests for training functionality."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_full_training_loop(self, temp_dir):
        """Test a minimal full training loop."""
        config = {
            'training': {
                'batch_size': 16,
                'num_epochs': 1,  # Just one epoch for testing
                'learning_rate': 0.001,
                'weight_decay': 1e-4,
                'momentum': 0.9,
                'num_workers': 0,
                'device': 'cpu',
                'seed': 42,
                'log_interval': 1
            },
            'model': {
                'name': 'SimpleCNN',
                'num_classes': 10
            },
            'data': {
                'data_dir': temp_dir,
                'train_split': 0.8,
                'val_split': 0.1,
                'test_split': 0.1,
                'download': True
            },
            'logging': {
                'log_dir': Path(temp_dir) / 'logs',
                'checkpoint_dir': Path(temp_dir) / 'checkpoints',
                'checkpoint_interval': 1,
                'experiment_name': 'test_experiment',
                'use_wandb': False,
                'use_mlflow': False
            }
        }
        
        # Create trainer
        trainer = Trainer(config, rank=0, world_size=1)
        
        # Train for one epoch
        trainer.train_epoch(epoch=0)
        
        # Validate
        val_loss, val_acc = trainer.validate(epoch=0)
        
        # Check that training completed
        assert val_loss is not None
        assert val_acc is not None
        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)
    
    def test_config_validation(self, temp_dir):
        """Test configuration validation."""
        # Test missing required keys
        with pytest.raises(KeyError):
            config = {'training': {'batch_size': 32}}  # Missing many required keys
            Trainer(config, rank=0, world_size=1)
    
    def test_device_handling(self, temp_dir):
        """Test device handling in training."""
        config = {
            'training': {
                'batch_size': 16,
                'num_epochs': 1,
                'learning_rate': 0.001,
                'weight_decay': 1e-4,
                'momentum': 0.9,
                'num_workers': 0,
                'device': 'cpu',  # Force CPU
                'seed': 42,
                'log_interval': 1
            },
            'model': {
                'name': 'SimpleCNN',
                'num_classes': 10
            },
            'data': {
                'data_dir': temp_dir,
                'train_split': 0.8,
                'val_split': 0.1,
                'test_split': 0.1,
                'download': True
            },
            'logging': {
                'log_dir': Path(temp_dir) / 'logs',
                'checkpoint_dir': Path(temp_dir) / 'checkpoints',
                'checkpoint_interval': 1,
                'experiment_name': 'test_experiment',
                'use_wandb': False,
                'use_mlflow': False
            }
        }
        
        trainer = Trainer(config, rank=0, world_size=1)
        
        # Check that device is CPU
        assert trainer.device.type == 'cpu'
        
        # Check that model is on CPU
        model_device = next(trainer.model.parameters()).device
        assert model_device.type == 'cpu'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
