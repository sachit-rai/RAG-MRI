"""
Pydantic schemas for API request/response validation.
"""

from typing import List, Dict, Optional
from pydantic import BaseModel, Field, field_validator


class PredictionResponse(BaseModel):
    """Response model for MRI prediction."""
    
    session_id: str = Field(..., description="Unique session identifier")
    predicted_class: str = Field(..., description="Predicted tumor type")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    all_probabilities: Dict[str, float] = Field(..., description="All class probabilities")
    top_3_predictions: List[tuple] = Field(..., description="Top 3 predictions with confidence")
    message: str = Field(..., description="Human-readable message")
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "abc123",
                "predicted_class": "glioma_tumor",
                "confidence": 0.87,
                "all_probabilities": {
                    "glioma_tumor": 0.87,
                    "meningioma_tumor": 0.08,
                    "pituitary_tumor": 0.03,
                    "no_tumor": 0.02
                },
                "top_3_predictions": [
                    ["glioma_tumor", 0.87],
                    ["meningioma_tumor", 0.08],
                    ["pituitary_tumor", 0.03]
                ],
                "message": "Analysis complete. Predicted tumor type: glioma_tumor with 87% confidence."
            }
        }


class ChatRequest(BaseModel):
    """Request model for chat interaction."""
    
    session_id: str = Field(..., description="Session identifier from prediction")
    message: str = Field(..., min_length=1, max_length=1000, description="User's message")
    
    @field_validator('message')
    @classmethod
    def validate_message(cls, v):
        """Validate and clean message."""
        v = v.strip()
        if not v:
            raise ValueError("Message cannot be empty")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "abc123",
                "message": "What are the treatment options for this tumor type?"
            }
        }


class ChatResponse(BaseModel):
    """Response model for chat interaction."""
    
    session_id: str = Field(..., description="Session identifier")
    message: str = Field(..., description="Assistant's response")
    sources: List[Dict] = Field(default=[], description="Retrieved source metadata")
    timestamp: str = Field(..., description="Response timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "abc123",
                "message": "For glioma tumors, treatment typically involves...",
                "sources": [
                    {
                        "type": "treatment",
                        "tumor_name": "glioma_tumor",
                        "display_name": "Glioma Tumor"
                    }
                ],
                "timestamp": "2025-01-15T10:30:00"
            }
        }


class ConversationHistoryResponse(BaseModel):
    """Response model for conversation history."""
    
    session_id: str
    messages: List[Dict] = Field(..., description="Conversation messages")
    prediction_result: Optional[Dict] = Field(None, description="Associated prediction")
    created_at: str
    last_updated: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "abc123",
                "messages": [
                    {
                        "role": "user",
                        "content": "What is this tumor?",
                        "timestamp": "2025-01-15T10:30:00"
                    },
                    {
                        "role": "assistant",
                        "content": "Based on the analysis...",
                        "timestamp": "2025-01-15T10:30:05"
                    }
                ],
                "prediction_result": {
                    "predicted_class": "glioma_tumor",
                    "confidence": 0.87
                },
                "created_at": "2025-01-15T10:25:00",
                "last_updated": "2025-01-15T10:30:05"
            }
        }


class ErrorResponse(BaseModel):
    """Response model for errors."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    status_code: int = Field(..., description="HTTP status code")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "Invalid session",
                "detail": "Session abc123 not found or expired",
                "status_code": 404
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Whether prediction model is loaded")
    vector_store_loaded: bool = Field(..., description="Whether vector store is loaded")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "model_loaded": True,
                "vector_store_loaded": True
            }
        }