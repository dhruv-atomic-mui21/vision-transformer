"""
FastAPI Application for Vision Transformer Image Classification
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import torch
import io
import base64
import numpy as np

from .schemas import PredictResponse, PredictionResult, HealthResponse, ErrorResponse

app = FastAPI(
    title="Vision Transformer API",
    description="Image classification using Vision Transformer",
    version="1.0.0"
)

# Global model instance
model = None
processor = None
device = "cpu"


@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    global model, processor, device
    from src.classifier import ViTClassifier
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = ViTClassifier(device=device)
    model = classifier.model
    processor = classifier.processor


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        device=device
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), top_k: int = 5):
    """Predict image class."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        inputs = processor(image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
        
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, probs.shape[-1]))
        
        predictions = [
            PredictionResult(
                class_id=idx.item(),
                class_name=model.config.id2label.get(idx.item(), str(idx.item())),
                confidence=prob.item()
            )
            for prob, idx in zip(top_probs, top_indices)
        ]
        
        return PredictResponse(predictions=predictions)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/attention")
async def get_attention(
    file: UploadFile = File(...),
    head_idx: int = 0,
    layer_idx: int = -1
):
    """
    Get attention visualization for an image.
    
    Args:
        file: Image file
        head_idx: Attention head to visualize (0-11 for ViT-Base)
        layer_idx: Layer to visualize (-1 for last layer)
        
    Returns:
        Base64-encoded attention heatmap image
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        inputs = processor(image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        
        # Get attention from specified layer
        attention = outputs.attentions[layer_idx]
        # Get attention from CLS token to patches
        attn_map = attention[0, head_idx, 0, 1:].cpu().numpy()
        
        # Reshape to grid
        grid_size = int(np.sqrt(len(attn_map)))
        attn_map = attn_map.reshape(grid_size, grid_size)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention map
        im = axes[1].imshow(attn_map, cmap='viridis')
        axes[1].set_title(f'Attention (Layer {layer_idx}, Head {head_idx})')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        
        plt.tight_layout()
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        
        return {
            "attention_image": img_base64,
            "head_idx": head_idx,
            "layer_idx": layer_idx,
            "grid_size": grid_size
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
