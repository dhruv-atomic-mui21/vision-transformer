"""
Model Export Utilities for Vision Transformer

Export models to ONNX, TorchScript, and quantized formats.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Tuple
import warnings


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 14,
    dynamic_batch: bool = True
):
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Output file path
        input_size: Input tensor size (B, C, H, W)
        opset_version: ONNX opset version
        dynamic_batch: Enable dynamic batch size
    """
    model.eval()
    dummy_input = torch.randn(*input_size)
    
    dynamic_axes = {}
    if dynamic_batch:
        dynamic_axes = {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes
    )
    print(f"Model exported to {output_path}")


def export_to_torchscript(
    model: nn.Module,
    output_path: str,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    method: str = 'trace'
):
    """
    Export model to TorchScript format.
    
    Args:
        model: PyTorch model
        output_path: Output file path
        input_size: Input tensor size
        method: 'trace' or 'script'
    """
    model.eval()
    
    if method == 'trace':
        dummy_input = torch.randn(*input_size)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scripted = torch.jit.trace(model, dummy_input)
    else:
        scripted = torch.jit.script(model)
    
    scripted.save(output_path)
    print(f"Model exported to {output_path}")


def quantize_model(
    model: nn.Module,
    quantization_type: str = 'dynamic'
) -> nn.Module:
    """
    Quantize model for faster inference.
    
    Args:
        model: PyTorch model
        quantization_type: 'dynamic' or 'static'
        
    Returns:
        Quantized model
    """
    model.eval()
    
    if quantization_type == 'dynamic':
        quantized = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization_type}")
    
    return quantized


def validate_onnx_export(
    model: nn.Module,
    onnx_path: str,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    rtol: float = 1e-3,
    atol: float = 1e-5
) -> dict:
    """
    Validate ONNX export by comparing outputs with PyTorch model.
    
    Args:
        model: Original PyTorch model
        onnx_path: Path to exported ONNX model
        input_size: Input tensor size for testing
        rtol: Relative tolerance for comparison
        atol: Absolute tolerance for comparison
        
    Returns:
        Validation report with pass/fail status and metrics
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime required: pip install onnxruntime")
    
    model.eval()
    
    # Create test input
    dummy_input = torch.randn(*input_size)
    
    # Get PyTorch output
    with torch.no_grad():
        pytorch_output = model(dummy_input)
        if isinstance(pytorch_output, tuple):
            pytorch_output = pytorch_output[0]  # Handle (logits, attentions) tuple
    
    pytorch_output = pytorch_output.numpy()
    
    # Get ONNX output
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    onnx_output = session.run(None, {input_name: dummy_input.numpy()})[0]
    
    # Compare outputs
    max_diff = float(abs(pytorch_output - onnx_output).max())
    mean_diff = float(abs(pytorch_output - onnx_output).mean())
    
    # Check if within tolerance
    passed = max_diff < atol + rtol * abs(pytorch_output).max()
    
    report = {
        'passed': passed,
        'max_difference': max_diff,
        'mean_difference': mean_diff,
        'pytorch_output_shape': list(pytorch_output.shape),
        'onnx_output_shape': list(onnx_output.shape),
        'rtol': rtol,
        'atol': atol
    }
    
    if passed:
        print(f"✓ ONNX validation PASSED (max diff: {max_diff:.2e})")
    else:
        print(f"✗ ONNX validation FAILED (max diff: {max_diff:.2e})")
    
    return report


if __name__ == "__main__":
    print("Model Export Utilities")
    print("Supports: ONNX, TorchScript, Quantization, Validation")
