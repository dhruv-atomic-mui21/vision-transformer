"""
Pydantic Schemas for Vision Transformer API
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class PredictionResult(BaseModel):
    """Single prediction result."""
    class_id: int
    class_name: Optional[str] = None
    confidence: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    """Prediction response."""
    predictions: List[PredictionResult]
    success: bool = True


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    model_loaded: bool = True
    device: str = "cpu"


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    success: bool = False
