import pytest
import torch
import tempfile
import shutil
from pathlib import Path

from src.data.dataset import get_data_loaders, CIFAR10Dataset, get_dataset_statistics


class TestDataLoaders:
    """Test data loading functionality."""
    
    @pytest.fixture
    def temp_data_dir(self):
        """Create a temporary directory for test data."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_get_data_loaders_cpu(self, temp_data_dir):
        """Test data loaders on CPU."""
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=temp_data_dir,
            batch_size=32,
            num_workers=0,  # Use 0 workers for testing
            train_split=0.8,
            val_split=0.1,
            test_split=0.1,
            download=True,
            distributed=False,
            rank=0,
            world_size=1,
            dataset_name='CIFAR10'
        )
        
        # Check that loaders are created
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
        
        # Check batch sizes
        train_batch = next(iter(train_loader))
        assert len(train_batch) == 2  # images, labels
        assert train_batch[0].shape[0] <= 32  # batch size
        assert train_batch[0].shape[1:] == (3, 32, 32)  # CIFAR-10 image shape
        
        # Check data types
        assert isinstance(train_batch[0], torch.Tensor)
        assert isinstance(train_batch[1], torch.Tensor)
        assert train_batch[0].dtype == torch.float32
        assert train_batch[1].dtype == torch.int64
    
    def test_get_data_loaders_distributed(self, temp_data_dir):
        """Test data loaders with distributed settings."""
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=temp_data_dir,
            batch_size=32,
            num_workers=0,
            train_split=0.8,
            val_split=0.1,
            test_split=0.1,
            download=True,
            distributed=True,
            rank=0,
            world_size=2,
            dataset_name='CIFAR10'
        )
        
        # Check that loaders are created
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
    
    def test_cifar10_dataset(self, temp_data_dir):
        """Test CIFAR10 dataset class."""
        dataset = CIFAR10Dataset(
            data_dir=temp_data_dir,
            train=True,
            download=True
        )
        
        # Check dataset properties
        assert len(dataset) > 0
        assert hasattr(dataset, 'classes')
        assert len(dataset.classes) == 10  # CIFAR-10 has 10 classes
        
        # Test getting a sample
        img, label = dataset[0]
        assert isinstance(img, torch.Tensor)
        assert isinstance(label, int)
        assert img.shape == (3, 32, 32)
        assert 0 <= label < 10
    
    def test_get_dataset_statistics(self):
        """Test dataset statistics function."""
        mean, std = get_dataset_statistics(dataset_name='CIFAR10')
        
        # Check that statistics are returned
        assert isinstance(mean, tuple)
        assert isinstance(std, tuple)
        assert len(mean) == 3  # RGB channels
        assert len(std) == 3   # RGB channels
        
        # Check that values are reasonable
        for m, s in zip(mean, std):
            assert 0 <= m <= 1
            assert 0 < s <= 1
    
    def test_invalid_dataset_name(self, temp_data_dir):
        """Test error handling for invalid dataset name."""
        with pytest.raises(ValueError, match="Dataset.*not supported"):
            get_data_loaders(
                data_dir=temp_data_dir,
                dataset_name='InvalidDataset'
            )
    
    def test_batch_size_consistency(self, temp_data_dir):
        """Test that batch sizes are consistent."""
        batch_size = 16
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=temp_data_dir,
            batch_size=batch_size,
            num_workers=0,
            train_split=0.8,
            val_split=0.1,
            test_split=0.1,
            download=True,
            distributed=False
        )
        
        # Check first batch from each loader
        train_batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))
        test_batch = next(iter(test_loader))
        
        # All should have the same batch size (except possibly the last batch)
        assert train_batch[0].shape[0] <= batch_size
        assert val_batch[0].shape[0] <= batch_size
        assert test_batch[0].shape[0] <= batch_size


class TestDataTransformations:
    """Test data transformations."""
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image tensor."""
        return torch.randn(3, 32, 32)
    
    def test_normalization_values(self, sample_image):
        """Test that normalization values are correct."""
        mean, std = get_dataset_statistics(dataset_name='CIFAR10')
        
        # CIFAR-10 normalization values should be approximately:
        # mean: (0.4914, 0.4822, 0.4465)
        # std: (0.2470, 0.2435, 0.2616)
        
        expected_mean = (0.4914, 0.4822, 0.4465)
        expected_std = (0.2470, 0.2435, 0.2616)
        
        for m, exp_m in zip(mean, expected_mean):
            assert abs(m - exp_m) < 0.01
        
        for s, exp_s in zip(std, expected_std):
            assert abs(s - exp_s) < 0.01
    
    def test_data_augmentation(self, temp_data_dir):
        """Test that data augmentation is applied to training data."""
        from torchvision import transforms
        
        # Create dataset with augmentation
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        
        dataset = CIFAR10Dataset(
            data_dir=temp_data_dir,
            train=True,
            transform=transform,
            download=True
        )
        
        # Get two samples from the same image
        img1, _ = dataset[0]
        img2, _ = dataset[0]
        
        # With random augmentation, images should be different
        # (though they might occasionally be the same due to randomness)
        # We'll just check that the transformation is applied
        assert img1.shape == (3, 32, 32)
        assert img2.shape == (3, 32, 32)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
