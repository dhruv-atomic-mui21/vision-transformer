"""
Attention Visualization Utilities for Vision Transformer

Provides tools for visualizing and interpreting attention patterns.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from typing import Optional, List, Tuple, Union
import cv2


class AttentionVisualizer:
    """
    Visualize attention maps from Vision Transformer.
    """
    
    def __init__(self, image_size: int = 224, patch_size: int = 16):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.grid_size = image_size // patch_size
        
    def visualize_attention(
        self,
        image: Union[np.ndarray, Image.Image],
        attention: torch.Tensor,
        head_idx: Optional[int] = None,
        layer_idx: int = -1,
        alpha: float = 0.6,
        cmap: str = 'viridis'
    ) -> np.ndarray:
        """
        Visualize attention map overlaid on image.
        
        Args:
            image: Original image
            attention: Attention tensor from model
            head_idx: Specific head to visualize (None for mean)
            layer_idx: Layer index (-1 for last)
            alpha: Overlay alpha
            cmap: Colormap for attention
            
        Returns:
            Visualization as numpy array
        """
        # Process image
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Get attention for CLS token (first token)
        if len(attention.shape) == 4:
            # Shape: (num_heads, seq_len, seq_len)
            attn = attention[0] if attention.shape[0] == 1 else attention
        else:
            attn = attention
            
        # Select head or average
        if head_idx is not None:
            attn_map = attn[head_idx, 0, 1:].cpu().numpy()
        else:
            attn_map = attn[:, 0, 1:].mean(0).cpu().numpy()
        
        # Reshape to grid
        attn_map = attn_map.reshape(self.grid_size, self.grid_size)
        
        # Resize to image size
        attn_map = cv2.resize(
            attn_map,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        
        # Apply colormap
        cmap_func = plt.get_cmap(cmap)
        attn_colored = (cmap_func(attn_map)[:, :, :3] * 255).astype(np.uint8)
        
        # Resize image if needed
        if image.shape[:2] != (self.image_size, self.image_size):
            image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Overlay
        overlay = cv2.addWeighted(image, 1 - alpha, attn_colored, alpha, 0)
        
        return overlay
    
    def visualize_all_heads(
        self,
        image: Union[np.ndarray, Image.Image],
        attention: torch.Tensor,
        layer_idx: int = -1,
        figsize: Tuple[int, int] = (16, 8)
    ) -> plt.Figure:
        """
        Visualize attention from all heads in a grid.
        
        Args:
            image: Original image
            attention: Attention tensor
            layer_idx: Layer index
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
            
        # Get number of heads
        if len(attention.shape) == 4:
            num_heads = attention.shape[1]
            attn = attention[0]
        else:
            num_heads = attention.shape[0]
            attn = attention
        
        # Calculate grid dimensions
        cols = 4
        rows = (num_heads + 3) // 4
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        
        for head_idx in range(num_heads):
            ax = axes[head_idx]
            
            # Get attention for this head
            attn_map = attn[head_idx, 0, 1:].cpu().numpy()
            attn_map = attn_map.reshape(self.grid_size, self.grid_size)
            
            # Resize
            attn_map = cv2.resize(
                attn_map,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_CUBIC
            )
            
            ax.imshow(image)
            ax.imshow(attn_map, alpha=0.5, cmap='hot')
            ax.set_title(f'Head {head_idx}')
            ax.axis('off')
        
        # Hide unused axes
        for idx in range(num_heads, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_attention_rollout(
        self,
        attentions: List[torch.Tensor],
        discard_ratio: float = 0.9,
        head_fusion: str = 'mean'
    ) -> np.ndarray:
        """
        Compute attention rollout across all layers.
        
        Attention rollout aggregates attention across all layers to show
        the effective attention from input patches to the CLS token.
        
        Args:
            attentions: List of attention tensors from each layer
            discard_ratio: Ratio of lowest attentions to discard
            head_fusion: How to fuse heads ('mean', 'max', 'min')
            
        Returns:
            Attention rollout map
        """
        result = torch.eye(attentions[0].shape[-1]).to(attentions[0].device)
        
        for attention in attentions:
            # Fuse heads
            if head_fusion == 'mean':
                attention_heads_fused = attention.mean(dim=1)
            elif head_fusion == 'max':
                attention_heads_fused = attention.max(dim=1)[0]
            elif head_fusion == 'min':
                attention_heads_fused = attention.min(dim=1)[0]
            else:
                raise ValueError(f"Unknown head_fusion: {head_fusion}")
            
            # Drop lowest attentions
            flat = attention_heads_fused.view(attention_heads_fused.size(0), -1)
            _, indices = flat.topk(int(flat.size(-1) * discard_ratio), dim=-1, largest=False)
            indices = indices[indices != 0]  # Keep CLS token
            flat[0, indices] = 0
            
            # Add identity (residual connection)
            I = torch.eye(attention_heads_fused.shape[-1]).to(attention_heads_fused.device)
            a = (attention_heads_fused + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)
            
            result = torch.matmul(a, result)
        
        # Get attention to CLS token
        mask = result[0, 0, 1:]
        mask = mask.cpu().numpy()
        
        # Reshape to spatial
        size = int(np.sqrt(len(mask)))
        mask = mask.reshape(size, size)
        
        return mask
    
    def plot_attention_rollout(
        self,
        image: Union[np.ndarray, Image.Image],
        attentions: List[torch.Tensor],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 4)
    ) -> plt.Figure:
        """
        Plot attention rollout visualization.
        
        Args:
            image: Original image
            attentions: List of attention tensors
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Compute rollout
        rollout = self.create_attention_rollout(attentions)
        
        # Resize
        rollout_resized = cv2.resize(
            rollout,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize
        rollout_resized = (rollout_resized - rollout_resized.min()) / \
                          (rollout_resized.max() - rollout_resized.min() + 1e-8)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention rollout
        axes[1].imshow(rollout_resized, cmap='hot')
        axes[1].set_title('Attention Rollout')
        axes[1].axis('off')
        
        # Overlay
        if image.shape[:2] != (self.image_size, self.image_size):
            image = cv2.resize(image, (self.image_size, self.image_size))
        axes[2].imshow(image)
        axes[2].imshow(rollout_resized, alpha=0.5, cmap='hot')
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def visualize_attention_heads(
    model,
    image: Union[str, Image.Image, np.ndarray],
    processor=None,
    device: str = 'cpu'
) -> plt.Figure:
    """
    Convenience function to visualize attention heads.
    
    Args:
        model: Vision Transformer model
        image: Input image
        processor: Optional image processor
        device: Device to use
        
    Returns:
        Matplotlib figure
    """
    # Load image
    if isinstance(image, str):
        img = Image.open(image).convert('RGB')
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = image
    
    # Process image
    if processor is not None:
        inputs = processor(img, return_tensors='pt')
        pixel_values = inputs['pixel_values'].to(device)
    else:
        # Default preprocessing
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        pixel_values = transform(img).unsqueeze(0).to(device)
    
    # Get attention
    model.eval()
    with torch.no_grad():
        if hasattr(model, 'forward'):
            outputs, attentions = model(pixel_values, return_attention=True)
        else:
            outputs = model(pixel_values, output_attentions=True)
            attentions = outputs.attentions
    
    # Visualize
    visualizer = AttentionVisualizer()
    img_array = np.array(img.resize((224, 224)))
    
    return visualizer.visualize_all_heads(img_array, attentions[-1])


def create_attention_animation(
    model,
    image: Union[str, Image.Image, np.ndarray],
    output_path: str,
    processor=None,
    device: str = 'cpu',
    fps: int = 2
):
    """
    Create an animation showing attention across layers.
    
    Args:
        model: Vision Transformer model
        image: Input image
        output_path: Path to save animation (gif)
        processor: Optional image processor
        device: Device to use
        fps: Frames per second
    """
    import imageio
    
    # Load image
    if isinstance(image, str):
        img = Image.open(image).convert('RGB')
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = image
    
    # Process image
    if processor is not None:
        inputs = processor(img, return_tensors='pt')
        pixel_values = inputs['pixel_values'].to(device)
    else:
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        pixel_values = transform(img).unsqueeze(0).to(device)
    
    # Get attention
    model.eval()
    with torch.no_grad():
        outputs, attentions = model(pixel_values, return_attention=True)
    
    # Create frames
    visualizer = AttentionVisualizer()
    img_array = np.array(img.resize((224, 224)))
    
    frames = []
    for layer_idx, attn in enumerate(attentions):
        overlay = visualizer.visualize_attention(
            img_array, attn, head_idx=None, alpha=0.5
        )
        
        # Add layer label
        frame = overlay.copy()
        cv2.putText(
            frame,
            f'Layer {layer_idx + 1}',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )
        frames.append(frame)
    
    # Save animation
    imageio.mimsave(output_path, frames, fps=fps)
    print(f"Animation saved to {output_path}")


if __name__ == "__main__":
    print("Attention Visualization Utilities")
    print("=" * 40)
    
    # Create visualizer
    visualizer = AttentionVisualizer(image_size=224, patch_size=16)
    print(f"Grid size: {visualizer.grid_size}x{visualizer.grid_size}")
    print(f"Number of patches: {visualizer.num_patches}")
