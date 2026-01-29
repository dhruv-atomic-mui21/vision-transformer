"""
Unit Tests for ONNX Export and Validation
"""

import pytest
import torch
import tempfile
import os
from pathlib import Path

from src.model import create_vit_tiny, create_vit_base, create_vit_huge
from src.export import export_to_onnx, export_to_torchscript, validate_onnx_export


class TestONNXExport:
    """Tests for ONNX export functionality."""
    
    def test_export_to_onnx(self):
        """Test basic ONNX export."""
        model = create_vit_tiny(num_classes=10)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model.onnx")
            export_to_onnx(model, onnx_path)
            
            assert os.path.exists(onnx_path)
            assert os.path.getsize(onnx_path) > 0
    
    def test_export_with_dynamic_batch(self):
        """Test ONNX export with dynamic batch size."""
        model = create_vit_tiny(num_classes=10)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model_dynamic.onnx")
            export_to_onnx(model, onnx_path, dynamic_batch=True)
            
            assert os.path.exists(onnx_path)


class TestONNXValidation:
    """Tests for ONNX validation functionality."""
    
    @pytest.mark.skipif(
        not pytest.importorskip("onnxruntime", reason="onnxruntime not installed"),
        reason="onnxruntime not installed"
    )
    def test_validate_onnx_export(self):
        """Test ONNX validation passes for correct export."""
        model = create_vit_tiny(num_classes=10)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "model.onnx")
            export_to_onnx(model, onnx_path)
            
            report = validate_onnx_export(model, onnx_path)
            
            assert report['passed'] is True
            assert report['max_difference'] < 1e-3
            assert report['pytorch_output_shape'] == [1, 10]
            assert report['onnx_output_shape'] == [1, 10]


class TestTorchScriptExport:
    """Tests for TorchScript export functionality."""
    
    def test_export_to_torchscript_trace(self):
        """Test TorchScript export via tracing."""
        model = create_vit_tiny(num_classes=10)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "model.pt")
            export_to_torchscript(model, script_path, method='trace')
            
            assert os.path.exists(script_path)
            
            # Verify loading works
            loaded = torch.jit.load(script_path)
            x = torch.randn(1, 3, 224, 224)
            output = loaded(x)
            assert output[0].shape == (1, 10)


class TestViTHuge:
    """Tests for ViT-Huge model variant."""
    
    def test_create_vit_huge(self):
        """Test ViT-Huge creation."""
        model = create_vit_huge(num_classes=10)
        
        # Check model configuration
        assert model.embed_dim == 1280
        assert len(model.blocks) == 32
        
        # Check forward pass
        x = torch.randn(1, 3, 224, 224)
        logits, _ = model(x)
        assert logits.shape == (1, 10)
    
    def test_vit_huge_parameters(self):
        """Test ViT-Huge has expected parameter count."""
        model = create_vit_huge(num_classes=1000)
        params = sum(p.numel() for p in model.parameters())
        
        # ViT-H/14 should have ~600M+ parameters
        assert params > 500_000_000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
