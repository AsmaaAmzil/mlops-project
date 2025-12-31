import os
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms
from torch.utils.data.distributed import DistributedSampler
import numpy as np
from loguru import logger


def get_cifar10_loaders(
    data_dir='./data',
    batch_size=64,
    num_workers=4,
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    download=True,
    distributed=False,
    rank=0,
    world_size=1
):
    """
    Get CIFAR-10 data loaders for training, validation, and testing.
    
    Args:
        data_dir (str): Directory to store the dataset
        batch_size (int): Batch size
        num_workers (int): Number of data loading workers
        train_split (float): Fraction of data for training
        val_split (float): Fraction of data for validation
        test_split (float): Fraction of data for testing
        download (bool): Whether to download the dataset if not found
        distributed (bool): Whether to use distributed training
        rank (int): Process rank for distributed training
        world_size (int): Number of processes for distributed training
        
    Returns:
        tuple: (train_loader, val_loader, test_loader, num_classes)
    """
    # Data augmentation and normalization for training
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    
    # Just normalization for validation and testing
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    
    # Load the full training dataset
    full_train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=train_transform
    )
    
    # Load the test dataset
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=download,
        transform=test_transform
    )
    
    # Calculate dataset sizes
    num_train = len(full_train_dataset)
    num_val = int(val_split * num_train)
    num_train = num_train - num_val
    
    # Split training data into training and validation sets
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(42)  # for reproducibility
    )
    
    # Apply test transform to validation set
    val_dataset.dataset.transform = test_transform
    
    # Create data loaders
    train_sampler = None
    val_sampler = None
    test_sampler = None
    
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        test_sampler = DistributedSampler(
            test_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        sampler=val_sampler,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        sampler=test_sampler,
        drop_last=False
    )
    
    # Log dataset information
    if rank == 0:
        logger.info(f'Training set size: {len(train_dataset)}')
        logger.info(f'Validation set size: {len(val_dataset)}')
        logger.info(f'Test set size: {len(test_dataset)}')
        logger.info(f'Number of classes: {len(full_train_dataset.classes)}')
    
    return train_loader, val_loader, test_loader, len(full_train_dataset.classes)


def get_data_loaders(
    data_dir='./data',
    batch_size=64,
    num_workers=4,
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    download=True,
    distributed=False,
    rank=0,
    world_size=1,
    dataset_name='CIFAR10'
):
    """
    Get data loaders for the specified dataset.
    
    Args:
        data_dir (str): Directory to store the dataset
        batch_size (int): Batch size
        num_workers (int): Number of data loading workers
        train_split (float): Fraction of data for training
        val_split (float): Fraction of data for validation
        test_split (float): Fraction of data for testing
        download (bool): Whether to download the dataset if not found
        distributed (bool): Whether to use distributed training
        rank (int): Process rank for distributed training
        world_size (int): Number of processes for distributed training
        dataset_name (str): Name of the dataset to load (currently only 'CIFAR10' is supported)
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    if dataset_name.upper() == 'CIFAR10':
        train_loader, val_loader, test_loader, _ = get_cifar10_loaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            train_split=train_split,
            val_split=val_split,
            test_split=test_split,
            download=download,
            distributed=distributed,
            rank=rank,
            world_size=world_size
        )
        return train_loader, val_loader, test_loader
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")


class CIFAR10Dataset(Dataset):
    """Custom dataset class for CIFAR-10 with support for data augmentation."""
    
    def __init__(self, data_dir='./data', train=True, transform=None, download=True):
        """
        Args:
            data_dir (str): Directory with the dataset
            train (bool): If True, load training data, else load test data
            transform (callable, optional): Optional transform to be applied on a sample
            download (bool): If True, downloads the dataset from the internet and puts it in data_dir
        """
        if transform is None:
            transform = transforms.ToTensor()

        self.dataset = datasets.CIFAR10(
            root=data_dir,
            train=train,
            download=download,
            transform=transform
        )
        self.classes = self.dataset.classes
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img, target = self.dataset[idx]
        return img, target


def get_dataset_statistics(data_dir='./data', dataset_name='CIFAR10'):
    """
    Calculate mean and standard deviation of the dataset.
    
    Args:
        data_dir (str): Directory containing the dataset
        dataset_name (str): Name of the dataset
        
    Returns:
        tuple: (mean, std) of the dataset
    """
    if dataset_name.upper() == 'CIFAR10':
        # CIFAR-10 statistics
        return (
            (0.4914, 0.4822, 0.4465),  # mean
            (0.2470, 0.2435, 0.2616)   # std
        )
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
