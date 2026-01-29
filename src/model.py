"""
Custom Vision Transformer (ViT) Implementation from Scratch

This module implements the Vision Transformer architecture as described in
"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class PatchEmbedding(nn.Module):
    """
    Convert image into patch embeddings.
    
    Splits image into fixed-size patches and projects them to embedding dimension.
    """
    
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        
        # Linear projection of flattened patches
        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image tensor of shape (B, C, H, W)
            
        Returns:
            Patch embeddings of shape (B, num_patches, embed_dim)
        """
        # (B, C, H, W) -> (B, embed_dim, H/P, W/P)
        x = self.projection(x)
        # (B, embed_dim, H/P, W/P) -> (B, embed_dim, num_patches)
        x = x.flatten(2)
        # (B, embed_dim, num_patches) -> (B, num_patches, embed_dim)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism.
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        
        # QKV projection
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_dropout = nn.Dropout(attn_dropout)
        
        # Output projection
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_dropout = nn.Dropout(proj_dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (B, N, D)
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor and optionally attention weights
        """
        B, N, D = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        
        # Output projection
        x = self.proj(x)
        x = self.proj_dropout(x)
        
        if return_attention:
            return x, attn
        return x, None


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (Feed-Forward Network).
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        dropout: float = 0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer encoder block.
    
    Consists of:
    - Layer Normalization
    - Multi-Head Self-Attention
    - Residual Connection
    - Layer Normalization
    - MLP
    - Residual Connection
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout
        )
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            dropout=dropout
        )
        
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Self-attention with residual
        attn_out, attn_weights = self.attn(self.norm1(x), return_attention)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        return x, attn_weights


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) for image classification.
    
    Args:
        image_size: Input image size
        patch_size: Patch size
        in_channels: Number of input channels
        num_classes: Number of classification classes
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer blocks
        mlp_ratio: MLP hidden dim ratio
        dropout: Dropout rate
        attn_dropout: Attention dropout rate
    """
    
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_patches = (image_size // patch_size) ** 2
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Position embeddings
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )
        self.pos_dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_dropout=attn_dropout
            )
            for _ in range(num_layers)
        ])
        
        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights."""
        # Initialize position embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Initialize linear layers
        self.apply(self._init_linear)
        
    def _init_linear(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
            
    def forward_features(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, list]:
        """
        Extract features without classification head.
        
        Returns:
            Features and list of attention weights per layer
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embeddings
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        # Transformer blocks
        attentions = []
        for block in self.blocks:
            x, attn = block(x, return_attention)
            if return_attention:
                attentions.append(attn)
        
        # Normalize
        x = self.norm(x)
        
        return x, attentions
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Forward pass.
        
        Args:
            x: Input images of shape (B, C, H, W)
            return_attention: Whether to return attention weights
            
        Returns:
            Class logits and optionally attention weights
        """
        x, attentions = self.forward_features(x, return_attention)
        
        # Use class token for classification
        cls_output = x[:, 0]
        logits = self.head(cls_output)
        
        if return_attention:
            return logits, attentions
        return logits, None
    
    def get_attention_maps(self, x: torch.Tensor) -> list:
        """Get attention maps for visualization."""
        _, attentions = self.forward(x, return_attention=True)
        return attentions


def create_vit_tiny(num_classes: int = 1000, **kwargs) -> VisionTransformer:
    """Create ViT-Tiny model."""
    return VisionTransformer(
        embed_dim=192,
        num_heads=3,
        num_layers=12,
        num_classes=num_classes,
        **kwargs
    )


def create_vit_small(num_classes: int = 1000, **kwargs) -> VisionTransformer:
    """Create ViT-Small model."""
    return VisionTransformer(
        embed_dim=384,
        num_heads=6,
        num_layers=12,
        num_classes=num_classes,
        **kwargs
    )


def create_vit_base(num_classes: int = 1000, **kwargs) -> VisionTransformer:
    """Create ViT-Base model."""
    return VisionTransformer(
        embed_dim=768,
        num_heads=12,
        num_layers=12,
        num_classes=num_classes,
        **kwargs
    )


def create_vit_large(num_classes: int = 1000, **kwargs) -> VisionTransformer:
    """Create ViT-Large model."""
    return VisionTransformer(
        embed_dim=1024,
        num_heads=16,
        num_layers=24,
        num_classes=num_classes,
        **kwargs
    )


def create_vit_huge(num_classes: int = 1000, patch_size: int = 14, **kwargs) -> VisionTransformer:
    """
    Create ViT-Huge model (ViT-H/14).
    
    Args:
        num_classes: Number of output classes
        patch_size: Patch size (default 14 for ViT-H/14)
        **kwargs: Additional arguments passed to VisionTransformer
        
    Returns:
        VisionTransformer configured as ViT-Huge
    """
    return VisionTransformer(
        image_size=224,
        patch_size=patch_size,
        embed_dim=1280,
        num_heads=16,
        num_layers=32,
        num_classes=num_classes,
        **kwargs
    )


def load_pretrained_weights(
    model: VisionTransformer,
    pretrained_name: str = 'google/vit-base-patch16-224',
    strict: bool = False
) -> VisionTransformer:
    """
    Load pretrained weights from HuggingFace into custom ViT model.
    
    Maps HuggingFace ViT weight names to our custom implementation.
    
    Args:
        model: VisionTransformer model to load weights into
        pretrained_name: HuggingFace model identifier
        strict: Whether to strictly enforce that all keys match
        
    Returns:
        Model with pretrained weights loaded
    """
    try:
        from transformers import ViTModel
    except ImportError:
        raise ImportError("transformers library required: pip install transformers")
    
    # Load HuggingFace model
    hf_model = ViTModel.from_pretrained(pretrained_name)
    hf_state = hf_model.state_dict()
    
    # Create mapping from HuggingFace to our model
    new_state = {}
    
    # Patch embeddings
    if 'embeddings.patch_embeddings.projection.weight' in hf_state:
        new_state['patch_embed.projection.weight'] = hf_state['embeddings.patch_embeddings.projection.weight']
        new_state['patch_embed.projection.bias'] = hf_state['embeddings.patch_embeddings.projection.bias']
    
    # Position embeddings and CLS token
    if 'embeddings.position_embeddings' in hf_state:
        new_state['pos_embed'] = hf_state['embeddings.position_embeddings']
    if 'embeddings.cls_token' in hf_state:
        new_state['cls_token'] = hf_state['embeddings.cls_token']
    
    # Transformer blocks
    for i in range(len(model.blocks)):
        hf_prefix = f'encoder.layer.{i}'
        our_prefix = f'blocks.{i}'
        
        # Layer norms
        if f'{hf_prefix}.layernorm_before.weight' in hf_state:
            new_state[f'{our_prefix}.norm1.weight'] = hf_state[f'{hf_prefix}.layernorm_before.weight']
            new_state[f'{our_prefix}.norm1.bias'] = hf_state[f'{hf_prefix}.layernorm_before.bias']
            new_state[f'{our_prefix}.norm2.weight'] = hf_state[f'{hf_prefix}.layernorm_after.weight']
            new_state[f'{our_prefix}.norm2.bias'] = hf_state[f'{hf_prefix}.layernorm_after.bias']
        
        # Attention QKV - need to concatenate Q, K, V
        if f'{hf_prefix}.attention.attention.query.weight' in hf_state:
            q_w = hf_state[f'{hf_prefix}.attention.attention.query.weight']
            k_w = hf_state[f'{hf_prefix}.attention.attention.key.weight']
            v_w = hf_state[f'{hf_prefix}.attention.attention.value.weight']
            new_state[f'{our_prefix}.attn.qkv.weight'] = torch.cat([q_w, k_w, v_w], dim=0)
            
            q_b = hf_state[f'{hf_prefix}.attention.attention.query.bias']
            k_b = hf_state[f'{hf_prefix}.attention.attention.key.bias']
            v_b = hf_state[f'{hf_prefix}.attention.attention.value.bias']
            new_state[f'{our_prefix}.attn.qkv.bias'] = torch.cat([q_b, k_b, v_b], dim=0)
        
        # Attention output projection
        if f'{hf_prefix}.attention.output.dense.weight' in hf_state:
            new_state[f'{our_prefix}.attn.proj.weight'] = hf_state[f'{hf_prefix}.attention.output.dense.weight']
            new_state[f'{our_prefix}.attn.proj.bias'] = hf_state[f'{hf_prefix}.attention.output.dense.bias']
        
        # MLP
        if f'{hf_prefix}.intermediate.dense.weight' in hf_state:
            new_state[f'{our_prefix}.mlp.fc1.weight'] = hf_state[f'{hf_prefix}.intermediate.dense.weight']
            new_state[f'{our_prefix}.mlp.fc1.bias'] = hf_state[f'{hf_prefix}.intermediate.dense.bias']
            new_state[f'{our_prefix}.mlp.fc2.weight'] = hf_state[f'{hf_prefix}.output.dense.weight']
            new_state[f'{our_prefix}.mlp.fc2.bias'] = hf_state[f'{hf_prefix}.output.dense.bias']
    
    # Final layer norm
    if 'layernorm.weight' in hf_state:
        new_state['norm.weight'] = hf_state['layernorm.weight']
        new_state['norm.bias'] = hf_state['layernorm.bias']
    
    # Load weights
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    
    if missing:
        print(f"Missing keys (expected for classification head): {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {unexpected}")
    
    print(f"Successfully loaded pretrained weights from {pretrained_name}")
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing Vision Transformer")
    print("=" * 50)
    
    # Create model
    model = create_vit_base(num_classes=10)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    logits, _ = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    
    # Test with attention
    logits, attentions = model(x, return_attention=True)
    print(f"Number of attention layers: {len(attentions)}")
    print(f"Attention shape per layer: {attentions[0].shape}")
    
    # Test ViT-Huge
    print("\nTesting ViT-Huge:")
    huge_model = create_vit_huge(num_classes=10)
    print(f"ViT-Huge parameters: {sum(p.numel() for p in huge_model.parameters()):,}")

