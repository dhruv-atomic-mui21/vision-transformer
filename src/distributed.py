"""
Distributed Training Utilities for Vision Transformer

Provides utilities for multi-GPU training with DistributedDataParallel (DDP).
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from typing import Optional, Tuple, Dict, Any
import random
import numpy as np


def setup_distributed(
    rank: int,
    world_size: int,
    backend: str = 'nccl',
    master_addr: str = 'localhost',
    master_port: str = '12355'
) -> None:
    """
    Initialize distributed training environment.
    
    Args:
        rank: Current process rank
        world_size: Total number of processes
        backend: Distributed backend ('nccl' for GPU, 'gloo' for CPU)
        master_addr: Master node address
        master_port: Master node port
    """
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = master_port
    
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    
    # Set device for this process
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)


def cleanup_distributed() -> None:
    """Clean up distributed training resources."""
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int, rank: int = 0) -> None:
    """
    Set random seeds for reproducibility across distributed processes.
    
    Args:
        seed: Base random seed
        rank: Process rank (seed is adjusted per rank)
    """
    actual_seed = seed + rank
    random.seed(actual_seed)
    np.random.seed(actual_seed)
    torch.manual_seed(actual_seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(actual_seed)
        torch.cuda.manual_seed_all(actual_seed)
        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rank() -> int:
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get total number of processes."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process() -> bool:
    """Check if current process is the main (rank 0) process."""
    return get_rank() == 0


def wrap_model_ddp(
    model: nn.Module,
    device_id: int,
    find_unused_parameters: bool = False,
    broadcast_buffers: bool = True
) -> DDP:
    """
    Wrap model with DistributedDataParallel.
    
    Args:
        model: PyTorch model to wrap
        device_id: GPU device ID for this process
        find_unused_parameters: Whether to find unused parameters
        broadcast_buffers: Whether to broadcast buffers
        
    Returns:
        DDP-wrapped model
    """
    model = model.to(device_id)
    
    return DDP(
        model,
        device_ids=[device_id],
        output_device=device_id,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers
    )


def create_distributed_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = False
) -> Tuple[DataLoader, DistributedSampler]:
    """
    Create a DataLoader with DistributedSampler for DDP training.
    
    Args:
        dataset: PyTorch dataset
        batch_size: Batch size per GPU
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data
        pin_memory: Whether to pin memory
        drop_last: Whether to drop the last incomplete batch
        
    Returns:
        Tuple of (DataLoader, DistributedSampler)
    """
    sampler = DistributedSampler(
        dataset,
        num_replicas=get_world_size(),
        rank=get_rank(),
        shuffle=shuffle
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
    
    return loader, sampler


def reduce_tensor(tensor: torch.Tensor, op: str = 'mean') -> torch.Tensor:
    """
    Reduce tensor across all processes.
    
    Args:
        tensor: Tensor to reduce
        op: Reduction operation ('mean', 'sum')
        
    Returns:
        Reduced tensor
    """
    if not dist.is_initialized():
        return tensor
    
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    
    if op == 'mean':
        rt /= get_world_size()
    
    return rt


def gather_tensors(tensor: torch.Tensor) -> torch.Tensor:
    """
    Gather tensors from all processes.
    
    Args:
        tensor: Tensor to gather (must be same size on all ranks)
        
    Returns:
        Concatenated tensor from all processes
    """
    if not dist.is_initialized():
        return tensor
    
    world_size = get_world_size()
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    
    return torch.cat(gathered, dim=0)


class DistributedTrainer:
    """
    Trainer class with DistributedDataParallel support.
    
    Handles multi-GPU training with proper gradient synchronization,
    checkpointing, and metric aggregation.
    """
    
    def __init__(
        self,
        model: nn.Module,
        rank: int,
        world_size: int,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        num_workers: int = 4,
        use_amp: bool = True,
        checkpoint_dir: str = 'checkpoints'
    ):
        """
        Initialize distributed trainer.
        
        Args:
            model: Model to train
            rank: Process rank
            world_size: Total number of processes
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
            batch_size: Batch size per GPU
            learning_rate: Learning rate
            num_workers: Data loading workers
            use_amp: Use automatic mixed precision
            checkpoint_dir: Directory for checkpoints
        """
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f'cuda:{rank}')
        self.use_amp = use_amp
        self.checkpoint_dir = checkpoint_dir
        
        # Wrap model with DDP
        self.model = wrap_model_ddp(model, rank)
        
        # Create distributed data loaders
        self.train_loader, self.train_sampler = create_distributed_dataloader(
            train_dataset, batch_size, num_workers, shuffle=True
        )
        
        self.val_loader = None
        if val_dataset is not None:
            self.val_loader, _ = create_distributed_dataloader(
                val_dataset, batch_size, num_workers, shuffle=False
            )
        
        # Optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        self.scaler = torch.cuda.amp.GradScaler() if use_amp else None
        self.criterion = nn.CrossEntropyLoss()
        
        # Create checkpoint directory
        if is_main_process():
            os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_sampler.set_epoch(epoch)  # Important for shuffling
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs, _ = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs, _ = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # Reduce metrics across all processes
        loss_tensor = torch.tensor([total_loss / len(self.train_loader)]).to(self.device)
        acc_tensor = torch.tensor([100. * correct / total]).to(self.device)
        
        avg_loss = reduce_tensor(loss_tensor).item()
        avg_acc = reduce_tensor(acc_tensor).item()
        
        return {'train_loss': avg_loss, 'train_acc': avg_acc}
    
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
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs, _ = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs, _ = self.model(images)
                loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # Reduce metrics
        loss_tensor = torch.tensor([total_loss / len(self.val_loader)]).to(self.device)
        acc_tensor = torch.tensor([100. * correct / total]).to(self.device)
        
        avg_loss = reduce_tensor(loss_tensor).item()
        avg_acc = reduce_tensor(acc_tensor).item()
        
        return {'val_loss': avg_loss, 'val_acc': avg_acc}
    
    def train(self, epochs: int) -> Dict[str, list]:
        """
        Train for multiple epochs.
        
        Args:
            epochs: Number of epochs to train
            
        Returns:
            Training history
        """
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            
            # Log on main process only
            if is_main_process():
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_metrics['train_loss']:.4f}, "
                      f"Train Acc: {train_metrics['train_acc']:.2f}%")
                if val_metrics:
                    print(f"  Val Loss: {val_metrics['val_loss']:.4f}, "
                          f"Val Acc: {val_metrics['val_acc']:.2f}%")
            
            # Update history
            history['train_loss'].append(train_metrics['train_loss'])
            history['train_acc'].append(train_metrics['train_acc'])
            if val_metrics:
                history['val_loss'].append(val_metrics['val_loss'])
                history['val_acc'].append(val_metrics['val_acc'])
            
            # Save checkpoint
            if is_main_process() and (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt')
        
        return history
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint (main process only)."""
        if not is_main_process():
            return
        
        # Save the underlying model, not the DDP wrapper
        model_state = self.model.module.state_dict()
        
        checkpoint = {
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        # Map to the correct device
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        if is_main_process():
            print(f"Checkpoint loaded: {path}")


def launch_distributed_training(
    train_fn,
    world_size: int,
    *args,
    **kwargs
):
    """
    Launch distributed training across multiple GPUs.
    
    Args:
        train_fn: Training function that takes (rank, world_size, *args, **kwargs)
        world_size: Number of GPUs to use
        *args: Additional arguments for train_fn
        **kwargs: Additional keyword arguments for train_fn
        
    Example:
        def train_worker(rank, world_size, model_class, dataset, epochs):
            setup_distributed(rank, world_size)
            set_seed(42, rank)
            
            model = model_class()
            trainer = DistributedTrainer(model, rank, world_size, dataset)
            trainer.train(epochs)
            
            cleanup_distributed()
        
        launch_distributed_training(
            train_worker,
            world_size=4,
            model_class=create_vit_base,
            dataset=train_dataset,
            epochs=100
        )
    """
    import torch.multiprocessing as mp
    
    mp.spawn(
        train_fn,
        args=(world_size, *args),
        nprocs=world_size,
        join=True
    )


if __name__ == "__main__":
    print("Distributed Training Utilities")
    print("=" * 50)
    print("\nUsage:")
    print("  from src.distributed import setup_distributed, DistributedTrainer")
    print("  setup_distributed(rank, world_size)")
    print("  trainer = DistributedTrainer(model, rank, world_size, dataset)")
    print("  trainer.train(epochs=100)")
