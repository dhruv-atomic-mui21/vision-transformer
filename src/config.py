"""
Configuration management for Vision Transformer models.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Vision Transformer model configuration."""
    
    # Image settings
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    
    # Transformer settings
    embed_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    attn_dropout: float = 0.0
    
    # Classification settings
    num_classes: int = 1000
    
    # Pretrained model
    pretrained_name: Optional[str] = 'google/vit-base-patch16-224'
    
    @property
    def num_patches(self) -> int:
        """Calculate number of patches."""
        return (self.image_size // self.patch_size) ** 2
    
    @property
    def mlp_hidden_dim(self) -> int:
        """Calculate MLP hidden dimension."""
        return int(self.embed_dim * self.mlp_ratio)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'image_size': self.image_size,
            'patch_size': self.patch_size,
            'in_channels': self.in_channels,
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'mlp_ratio': self.mlp_ratio,
            'dropout': self.dropout,
            'attn_dropout': self.attn_dropout,
            'num_classes': self.num_classes,
            'pretrained_name': self.pretrained_name,
        }
    
    def save(self, path: str):
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ModelConfig':
        """Load config from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    @classmethod
    def vit_tiny(cls, num_classes: int = 1000) -> 'ModelConfig':
        """ViT-Tiny configuration."""
        return cls(
            embed_dim=192,
            num_heads=3,
            num_layers=12,
            num_classes=num_classes,
            pretrained_name=None,
        )
    
    @classmethod
    def vit_small(cls, num_classes: int = 1000) -> 'ModelConfig':
        """ViT-Small configuration."""
        return cls(
            embed_dim=384,
            num_heads=6,
            num_layers=12,
            num_classes=num_classes,
            pretrained_name=None,
        )
    
    @classmethod
    def vit_base(cls, num_classes: int = 1000) -> 'ModelConfig':
        """ViT-Base configuration."""
        return cls(
            embed_dim=768,
            num_heads=12,
            num_layers=12,
            num_classes=num_classes,
            pretrained_name='google/vit-base-patch16-224',
        )
    
    @classmethod
    def vit_large(cls, num_classes: int = 1000) -> 'ModelConfig':
        """ViT-Large configuration."""
        return cls(
            embed_dim=1024,
            num_heads=16,
            num_layers=24,
            num_classes=num_classes,
            pretrained_name='google/vit-large-patch16-224',
        )
    
    @classmethod
    def vit_huge(cls, num_classes: int = 1000, patch_size: int = 14) -> 'ModelConfig':
        """ViT-Huge/14 configuration."""
        return cls(
            image_size=224,
            patch_size=patch_size,
            embed_dim=1280,
            num_heads=16,
            num_layers=32,
            num_classes=num_classes,
            pretrained_name=None,  # No standard pretrained available
        )


@dataclass
class TrainConfig:
    """Training configuration."""
    
    # Training parameters
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    
    # Learning rate schedule
    lr_scheduler: str = 'cosine'  # 'cosine', 'step', 'plateau'
    lr_step_size: int = 30
    lr_gamma: float = 0.1
    
    # Optimization
    optimizer: str = 'adamw'  # 'adamw', 'adam', 'sgd'
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    
    # Augmentation
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    
    # Checkpointing
    save_every: int = 5
    checkpoint_dir: str = 'checkpoints'
    
    # Logging
    log_every: int = 100
    use_wandb: bool = False
    project_name: str = 'vit-classifier'
    
    # Device
    device: str = 'cuda'
    num_workers: int = 4
    pin_memory: bool = True
    
    # Mixed precision
    use_amp: bool = True
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class DataConfig:
    """Dataset configuration."""
    
    # Data paths
    data_dir: str = 'data'
    train_dir: str = 'train'
    val_dir: str = 'val'
    test_dir: str = 'test'
    
    # Image settings
    image_size: int = 224
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    
    # Augmentation
    use_augmentation: bool = True
    random_crop: bool = True
    random_flip: bool = True
    color_jitter: float = 0.4
    auto_augment: Optional[str] = 'rand-m9-mstd0.5'
    
    # Dataset
    num_classes: Optional[int] = None
    class_names: Optional[List[str]] = None
    
    @property
    def train_path(self) -> Path:
        """Get training data path."""
        return Path(self.data_dir) / self.train_dir
    
    @property
    def val_path(self) -> Path:
        """Get validation data path."""
        return Path(self.data_dir) / self.val_dir
    
    @property
    def test_path(self) -> Path:
        """Get test data path."""
        return Path(self.data_dir) / self.test_dir


@dataclass
class Config:
    """Complete configuration."""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def save(self, path: str):
        """Save complete config."""
        config_dict = {
            'model': self.model.to_dict(),
            'train': self.train.to_dict(),
            'data': {k: v for k, v in self.data.__dict__.items() 
                     if not k.startswith('_')},
        }
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'Config':
        """Load complete config."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(
            model=ModelConfig(**data.get('model', {})),
            train=TrainConfig(**data.get('train', {})),
            data=DataConfig(**data.get('data', {})),
        )


if __name__ == "__main__":
    # Example usage
    config = Config()
    print("Model Config:")
    print(f"  Embed dim: {config.model.embed_dim}")
    print(f"  Num patches: {config.model.num_patches}")
    print(f"\nTrain Config:")
    print(f"  Epochs: {config.train.epochs}")
    print(f"  LR: {config.train.learning_rate}")
