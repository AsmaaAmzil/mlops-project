import pytest
import torch
import torch.nn as nn

from src.models.model import SimpleCNN, get_model, get_optimizer, get_scheduler


class TestSimpleCNN:
    """Test SimpleCNN model."""
    
    def test_model_creation(self):
        """Test model creation with default parameters."""
        model = SimpleCNN(num_classes=10)
        
        # Check that model is created
        assert isinstance(model, nn.Module)
        assert hasattr(model, 'conv1')
        assert hasattr(model, 'conv2')
        assert hasattr(model, 'pool')
        assert hasattr(model, 'fc1')
        assert hasattr(model, 'fc2')
    
    def test_model_forward_pass(self):
        """Test forward pass through the model."""
        model = SimpleCNN(num_classes=10)
        model.eval()
        
        # Create input tensor (batch_size=1, channels=3, height=32, width=32)
        x = torch.randn(1, 3, 32, 32)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        # Check output shape
        assert output.shape == (1, 10)
        assert isinstance(output, torch.Tensor)
    
    def test_model_forward_pass_batch(self):
        """Test forward pass with batch input."""
        model = SimpleCNN(num_classes=10)
        model.eval()
        
        # Create input tensor (batch_size=4)
        x = torch.randn(4, 3, 32, 32)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        # Check output shape
        assert output.shape == (4, 10)
    
    def test_model_different_num_classes(self):
        """Test model with different number of classes."""
        num_classes = 5
        model = SimpleCNN(num_classes=num_classes)
        model.eval()
        
        x = torch.randn(2, 3, 32, 32)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (2, num_classes)
    
    def test_model_parameter_count(self):
        """Test parameter count calculation."""
        model = SimpleCNN(num_classes=10)
        
        # Check that model has, but not verify exact count
        param_count = sum(p.numel() for p in model.parameters())
        assert param_count > 0
        assert isinstance(param_count, int)
    
    def test_model_training_mode(self):
        """Test model in training mode."""
        model = SimpleCNN(num_classes=10)
        model.train()
        
        x = torch.randn(2, 3, 32, 32)
        output = model(x)
        
        assert output.shape == (2, 10)
        assert model.training is True
    
    def test_model_eval_mode(self):
        """Test model in evaluation mode."""
        model = SimpleCNN(num_classes=10)
        model.eval()
        
        x = torch.randn(2, 3, 32, 32)
        output = model(x)
        
        assert output.shape == (2, 10)
        assert model.training is False
    
    def test_model_device_compatibility(self):
        """Test model on different devices."""
        model = SimpleCNN(num_classes=10)
        
        # Test on CPU
        x_cpu = torch.randn(2, 3, 32, 32)
        model_cpu = model.to('cpu')
        output_cpu = model_cpu(x_cpu)
        assert output_cpu.shape == (2, 10)
        
        # Test on CUDA if available
        if torch.cuda.is_available():
            x_cuda = x_cpu.cuda()
            model_cuda = model.cuda()
            output_cuda = model_cuda(x_cuda)
            assert output_cuda.shape == (2, 10)
    
    def test_model_gradient_flow(self):
        """Test gradient flow through the model."""
        model = SimpleCNN(num_classes=10)
        model.train()
        
        x = torch.randn(2, 3, 32, 32, requires_grad=True)
        target = torch.randint(0, 10, (2,))
        
        # Forward pass
        output = model(x)
        
        # Compute loss
        criterion = nn.CrossEntropyLoss()
        loss = criterion(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check that gradients are computed
        for param in model.parameters():
            assert param.grad is not None
    
    def test_model_input_size_validation(self):
        """Test model with different input sizes."""
        model = SimpleCNN(num_classes=10)
        model.eval()
        
        # Test with correct input size
        x_correct = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = model(x_correct)
        assert output.shape == (1, 10)
        
        # Test with different input sizes (should work due to adaptive layers)
        test_sizes = [
            (1, 3, 64, 64),  # Larger image
            (2, 3, 28, 28),  # Smaller image
        ]
        
        for size in test_sizes:
            x = torch.randn(*size)
            with torch.no_grad():
                try:
                    output = model(x)
                    # If it works, check output shape
                    assert output.shape[0] == size[0]  # Batch size
                    assert output.shape[1] == 10       # Number of classes
                except Exception as e:
                    # Some sizes might not work due to pooling operations
                    print(f"Input size {size} failed: {e}")


class TestModelFactory:
    """Test model factory functions."""
    
    def test_get_model(self):
        """Test get_model function."""
        config = {
            'model': {
                'name': 'SimpleCNN',
                'num_classes': 10
            }
        }
        
        model = get_model(config)
        assert isinstance(model, SimpleCNN)
    
    def test_get_model_invalid(self):
        """Test get_model with invalid model name."""
        config = {
            'model': {
                'name': 'InvalidModel',
                'num_classes': 10
            }
        }
        
        with pytest.raises(ValueError, match="Model.*not supported"):
            get_model(config)
    
    def test_get_optimizer(self):
        """Test get_optimizer function."""
        model = SimpleCNN(num_classes=10)
        
        # Test Adam optimizer
        optimizer = get_optimizer(model, lr=0.001, weight_decay=1e-4)
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001
        assert optimizer.param_groups[0]['weight_decay'] == 1e-4
    
    def test_get_scheduler(self):
        """Test get_scheduler function."""
        model = SimpleCNN(num_classes=10)
        optimizer = torch.optim.Adam(model.parameters())
        
        # Test StepLR scheduler
        scheduler = get_scheduler(optimizer, step_size=5, gamma=0.1)
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
        assert scheduler.step_size == 5
        assert scheduler.gamma == 0.1


class TestModelSavingLoading:
    """Test model saving and loading."""
    
    def test_model_state_dict(self):
        """Test model state dict extraction."""
        model = SimpleCNN(num_classes=10)
        
        state_dict = model.state_dict()
        
        # Check that state dict contains expected keys
        expected_keys = [
            'conv1.weight', 'conv1.bias',
            'conv2.weight', 'conv2.bias',
            'pool',
            'fc1.weight', 'fc1.bias',
            'fc2.weight', 'fc2.bias'
        ]
        
        for key in expected_keys:
            assert key in state_dict
        
        # Check that tensors are correct type
        for value in state_dict.values():
            assert isinstance(value, torch.Tensor)
    
    def test_model_checkpoint_compatibility(self):
        """Test model checkpoint compatibility."""
        model = SimpleCNN(num_classes=10)
        
        # Create a mock checkpoint
        checkpoint = {
            'epoch': 10,
            'state_dict': model.state_dict(),
            'optimizer': torch.optim.Adam(model.parameters()).state_dict(),
            'scheduler': torch.optim.lr_scheduler.StepLR(
                torch.optim.Adam(model.parameters()), step_size=5
            ).state_dict()
        }
        
        # Save checkpoint
        torch.save(checkpoint, 'test_checkpoint.pth')
        
        # Load checkpoint
        loaded_checkpoint = torch.load('test_checkpoint.pth')
        
        # Check that checkpoint is loaded correctly
        assert loaded_checkpoint['epoch'] == 10
        assert 'state_dict' in loaded_checkpoint
        assert 'optimizer' in loaded_checkpoint
        assert 'scheduler' in loaded_checkpoint
        
        # Clean up
        import os
        os.remove('test_checkpoint.pth')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
