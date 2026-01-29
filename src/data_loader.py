"""
Data Loading Utilities for Vision Transformer

Provides dataset classes, transforms, and data loader factories.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple, List, Callable, Dict, Any
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json


class ImageDataset(Dataset):
    """
    Custom image dataset for Vision Transformer.
    
    Supports:
    - Folder-based datasets (ImageFolder structure)
    - CSV-based datasets with image paths and labels
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        is_train: bool = True,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    ):
        """
        Initialize dataset.
        
        Args:
            root_dir: Root directory containing class folders
            transform: Image transform
            is_train: Whether this is training set
            extensions: Valid image extensions
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_train = is_train
        self.extensions = extensions
        
        # Find classes and images
        self.classes, self.class_to_idx = self._find_classes()
        self.samples = self._find_samples()
        
    def _find_classes(self) -> Tuple[List[str], Dict[str, int]]:
        """Find class folders."""
        classes = sorted([
            d.name for d in self.root_dir.iterdir()
            if d.is_dir()
        ])
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        return classes, class_to_idx
    
    def _find_samples(self) -> List[Tuple[Path, int]]:
        """Find all samples."""
        samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            class_idx = self.class_to_idx[class_name]
            
            for file_path in class_dir.iterdir():
                if file_path.suffix.lower() in self.extensions:
                    samples.append((file_path, class_idx))
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Apply transform
        if self.transform:
            if isinstance(self.transform, A.Compose):
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                image = Image.fromarray(image)
                image = self.transform(image)
        
        return image, label
    
    @property
    def num_classes(self) -> int:
        return len(self.classes)


class CSVDataset(Dataset):
    """
    Dataset from CSV file with image paths and labels.
    """
    
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        transform: Optional[Callable] = None,
        image_col: str = 'image',
        label_col: str = 'label'
    ):
        import pandas as pd
        
        self.image_dir = Path(image_dir)
        self.transform = transform
        
        # Load CSV
        self.df = pd.read_csv(csv_path)
        self.image_col = image_col
        self.label_col = label_col
        
        # Create label mapping
        unique_labels = sorted(self.df[label_col].unique())
        self.class_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.classes = unique_labels
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row[self.image_col]
        label = self.class_to_idx[row[self.label_col]]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        if self.transform:
            if isinstance(self.transform, A.Compose):
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                image = Image.fromarray(image)
                image = self.transform(image)
        
        return image, label
    
    @property
    def num_classes(self) -> int:
        return len(self.classes)


def get_train_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    use_albumentations: bool = True
) -> Callable:
    """
    Get training transforms with augmentation.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        use_albumentations: Use albumentations library
        
    Returns:
        Transform callable
    """
    if use_albumentations:
        return A.Compose([
            A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.CoarseDropout(
                max_holes=8, max_height=image_size // 8, max_width=image_size // 8,
                min_holes=1, min_height=image_size // 16, min_width=image_size // 16,
                p=0.3
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def get_val_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    use_albumentations: bool = True
) -> Callable:
    """
    Get validation/test transforms (no augmentation).
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        use_albumentations: Use albumentations library
        
    Returns:
        Transform callable
    """
    if use_albumentations:
        return A.Compose([
            A.Resize(height=int(image_size * 1.14), width=int(image_size * 1.14)),
            A.CenterCrop(height=image_size, width=image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def create_data_loaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    test_dir: Optional[str] = None,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4,
    pin_memory: bool = True,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1
) -> Dict[str, Any]:
    """
    Create data loaders for training, validation, and test.
    
    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        test_dir: Test data directory
        batch_size: Batch size (per GPU when distributed)
        image_size: Target image size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        distributed: Enable distributed training samplers
        rank: Process rank for distributed training
        world_size: Total processes for distributed training
        
    Returns:
        Dictionary of data loaders (and samplers when distributed)
    """
    from torch.utils.data.distributed import DistributedSampler
    
    loaders = {}
    samplers = {} if distributed else None
    
    # Training loader
    train_transform = get_train_transforms(image_size)
    train_dataset = ImageDataset(train_dir, transform=train_transform, is_train=True)
    
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        samplers['train'] = train_sampler
        loaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
    else:
        loaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
    
    # Validation loader
    if val_dir:
        val_transform = get_val_transforms(image_size)
        val_dataset = ImageDataset(val_dir, transform=val_transform, is_train=False)
        
        if distributed:
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False
            )
            samplers['val'] = val_sampler
            loaders['val'] = DataLoader(
                val_dataset,
                batch_size=batch_size,
                sampler=val_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
        else:
            loaders['val'] = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
    
    # Test loader
    if test_dir:
        test_transform = get_val_transforms(image_size)
        test_dataset = ImageDataset(test_dir, transform=test_transform, is_train=False)
        
        if distributed:
            test_sampler = DistributedSampler(
                test_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False
            )
            samplers['test'] = test_sampler
            loaders['test'] = DataLoader(
                test_dataset,
                batch_size=batch_size,
                sampler=test_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
        else:
            loaders['test'] = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
    
    if distributed:
        return {'loaders': loaders, 'samplers': samplers}
    return loaders


def collate_fn(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Custom collate function for batching.
    
    Args:
        batch: List of (image, label) tuples
        
    Returns:
        Batched images and labels
    """
    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch])
    return images, labels


if __name__ == "__main__":
    print("Data Loading Utilities")
    print("=" * 40)
    
    # Test transforms
    train_tf = get_train_transforms(224)
    val_tf = get_val_transforms(224)
    
    print("Train transforms created")
    print("Validation transforms created")
    
    # Test with random image
    dummy_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    result = train_tf(image=dummy_image)
    print(f"Transformed image shape: {result['image'].shape}")
