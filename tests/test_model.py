"""
Unit Tests for Custom ViT Model
"""

import pytest
import torch
from src.model import (
    PatchEmbedding,
    MultiHeadSelfAttention,
    TransformerBlock,
    VisionTransformer,
    create_vit_tiny,
    create_vit_base
)


class TestPatchEmbedding:
    """Tests for PatchEmbedding module."""
    
    def test_output_shape(self):
        """Test patch embedding output shape."""
        patch_embed = PatchEmbedding(image_size=224, patch_size=16, embed_dim=768)
        x = torch.randn(2, 3, 224, 224)
        output = patch_embed(x)
        
        expected_patches = (224 // 16) ** 2  # 196
        assert output.shape == (2, expected_patches, 768)
    
    def test_num_patches(self):
        """Test number of patches calculation."""
        patch_embed = PatchEmbedding(image_size=224, patch_size=16)
        assert patch_embed.num_patches == 196


class TestMultiHeadSelfAttention:
    """Tests for MultiHeadSelfAttention module."""
    
    def test_output_shape(self):
        """Test attention output shape."""
        attn = MultiHeadSelfAttention(embed_dim=768, num_heads=12)
        x = torch.randn(2, 197, 768)  # batch, seq_len, embed_dim
        output, _ = attn(x)
        assert output.shape == x.shape
    
    def test_attention_weights_shape(self):
        """Test attention weights shape."""
        attn = MultiHeadSelfAttention(embed_dim=768, num_heads=12)
        x = torch.randn(2, 197, 768)
        _, weights = attn(x, return_attention=True)
        assert weights.shape == (2, 12, 197, 197)


class TestVisionTransformer:
    """Tests for VisionTransformer model."""
    
    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        model = create_vit_tiny(num_classes=10)
        x = torch.randn(2, 3, 224, 224)
        logits, _ = model(x)
        assert logits.shape == (2, 10)
    
    def test_with_attention(self):
        """Test forward pass with attention output."""
        model = create_vit_tiny(num_classes=10)
        x = torch.randn(1, 3, 224, 224)
        logits, attentions = model(x, return_attention=True)
        
        assert logits.shape == (1, 10)
        assert len(attentions) == 12  # 12 layers
    
    def test_feature_extraction(self):
        """Test feature extraction."""
        model = create_vit_tiny(num_classes=10)
        x = torch.randn(2, 3, 224, 224)
        features, _ = model.forward_features(x)
        
        assert features.shape == (2, 197, 192)  # batch, seq+cls, embed_dim


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
