"""
Training Script for Vision Transformer

Provides comprehensive training with:
- Mixed precision training
- Learning rate scheduling
- Checkpoint management
- Logging and metrics
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Optional, Dict, Callable, Any
import time
import json
from dataclasses import asdict

from .config import TrainConfig, ModelConfig
from .model import VisionTransformer, create_vit_base
from .data_loader import create_data_loaders


class Trainer:
    """
    Vision Transformer trainer with modern training techniques.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[TrainConfig] = None,
        device: Optional[str] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to use
        """
        self.config = config or TrainConfig()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Setup training components
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_criterion()
        
        # Mixed precision
        self.scaler = GradScaler() if self.config.use_amp else None
        
        # Tracking
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
    def _setup_optimizer(self):
        """Setup optimizer."""
        if self.config.optimizer == 'adamw':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate
            )
        elif self.config.optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")
            
    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        if self.config.lr_scheduler == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs
            )
        elif self.config.lr_scheduler == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.lr_step_size,
                gamma=self.config.lr_gamma
            )
        elif self.config.lr_scheduler == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=self.config.lr_gamma,
                patience=5
            )
        else:
            self.scheduler = None
            
    def _setup_criterion(self):
        """Setup loss function."""
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=self.config.label_smoothing
        )
        
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.config.use_amp and self.scaler:
                with autocast():
                    if hasattr(self.model, 'forward'):
                        outputs, _ = self.model(images)
                    else:
                        outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.grad_clip
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if hasattr(self.model, 'forward'):
                    outputs, _ = self.model(images)
                else:
                    outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.grad_clip
                    )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Logging
            if batch_idx % self.config.log_every == 0:
                avg_loss = total_loss / num_batches
                print(f"  Batch {batch_idx}/{len(self.train_loader)}, Loss: {avg_loss:.4f}")
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            if hasattr(self.model, 'forward'):
                outputs, _ = self.model(images)
            else:
                outputs = self.model(images)
            
            loss = self.criterion(outputs, labels)
            total_loss += loss.item()
            
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        return {
            'val_loss': total_loss / len(self.val_loader),
            'val_acc': correct / total
        }
    
    def train(self, epochs: Optional[int] = None) -> Dict[str, list]:
        """
        Train the model.
        
        Args:
            epochs: Number of epochs (uses config if None)
            
        Returns:
            Training history
        """
        epochs = epochs or self.config.epochs
        
        print(f"Training on {self.device}")
        print(f"Epochs: {epochs}")
        print("=" * 50)
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            start_time = time.time()
            
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # Validate
            val_metrics = self.validate()
            if val_metrics:
                self.history['val_loss'].append(val_metrics['val_loss'])
                self.history['val_acc'].append(val_metrics['val_acc'])
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get('val_acc', train_loss))
                else:
                    self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Print epoch summary
            elapsed = time.time() - start_time
            print(f"  Train Loss: {train_loss:.4f}")
            if val_metrics:
                print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
                print(f"  Val Acc: {val_metrics['val_acc']:.2%}")
            print(f"  LR: {current_lr:.6f}")
            print(f"  Time: {elapsed:.1f}s")
            
            # Save best model
            if val_metrics and val_metrics['val_acc'] > self.best_val_acc:
                self.best_val_acc = val_metrics['val_acc']
                self.save_checkpoint('best.pt')
                print(f"  New best! Saved checkpoint.")
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pt')
        
        # Save final model
        self.save_checkpoint('final.pt')
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        """Save checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config.to_dict(),
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, self.checkpoint_dir / filename)
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch'] + 1
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")


def train_vit(
    train_dir: str,
    val_dir: Optional[str] = None,
    num_classes: int = 10,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    checkpoint_dir: str = 'checkpoints',
    resume_from: Optional[str] = None
) -> Dict[str, list]:
    """
    Convenience function to train ViT.
    
    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        num_classes: Number of classes
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        checkpoint_dir: Checkpoint directory
        resume_from: Path to checkpoint to resume from
        
    Returns:
        Training history
    """
    # Create data loaders
    loaders = create_data_loaders(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=batch_size
    )
    
    # Create model
    model = create_vit_base(num_classes=num_classes)
    
    # Create config
    config = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        checkpoint_dir=checkpoint_dir
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=loaders['train'],
        val_loader=loaders.get('val'),
        config=config
    )
    
    # Resume if specified
    if resume_from:
        trainer.load_checkpoint(resume_from)
    
    # Train
    history = trainer.train()
    
    return history


if __name__ == "__main__":
    print("Training Script for Vision Transformer")
    print("=" * 50)
    print("\nUsage:")
    print("  from src.train import train_vit")
    print("  history = train_vit('data/train', 'data/val', num_classes=10)")
