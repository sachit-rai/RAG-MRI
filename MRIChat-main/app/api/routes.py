"""
API routes for brain tumor MRI analysis and chat.
"""

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

from app.config import settings
from app.models.predictor import get_predictor
from app.utils.chat_manager import get_chat_manager
from app.utils.image_processing import validate_image
from app.api.schemas import (
    PredictionResponse,
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    ErrorResponse,
    HealthResponse
)

# Create router
router = APIRouter(prefix="/api/v1", tags=["Brain Tumor Analysis"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze MRI scan for brain tumor detection",
    responses={
        200: {"description": "Successful prediction"},
        400: {"model": ErrorResponse, "description": "Invalid image file"},
        500: {"model": ErrorResponse, "description": "Prediction failed"}
    }
)
async def predict_tumor(
    file: UploadFile = File(..., description="MRI scan image file")
) -> PredictionResponse:
    """
    Upload an MRI scan and receive tumor classification prediction.
    
    Creates a new chat session for discussing the results.
    
    - **file**: MRI image file (JPEG, PNG)
    - Returns prediction results with session ID for chat
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed: {settings.ALLOWED_EXTENSIONS}"
        )
    
    # Validate file size
    contents = await file.read()
    if len(contents) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB"
        )
    
    # Save uploaded file temporarily
    temp_filename = f"{uuid.uuid4()}{file_ext}"
    temp_path = settings.UPLOAD_DIR / temp_filename
    
    try:
        with open(temp_path, 'wb') as f:
            f.write(contents)
        
        # Validate image can be opened
        if not validate_image(str(temp_path)):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or corrupted image file"
            )
        
        # Run prediction
        predictor = get_predictor()
        prediction = predictor.predict(str(temp_path))
        
        # Create chat session with prediction context
        chat_manager = get_chat_manager()
        session_id = chat_manager.create_session(prediction)
        
        # Format response
        response_msg = (
            f"Analysis complete. Predicted tumor type: {prediction['predicted_class']} "
            f"with {prediction['confidence']:.1%} confidence."
        )
        
        return PredictionResponse(
            session_id=session_id,
            predicted_class=prediction['predicted_class'],
            confidence=prediction['confidence'],
            all_probabilities=prediction['all_probabilities'],
            top_3_predictions=prediction['top_3_predictions'],
            message=response_msg
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )
    
    finally:
        # Clean up temporary file
        if temp_path.exists():
            temp_path.unlink()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Chat about MRI analysis results",
    responses={
        200: {"description": "Successful response"},
        404: {"model": ErrorResponse, "description": "Session not found"},
        500: {"model": ErrorResponse, "description": "Chat processing failed"}
    }
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Chat with the AI assistant about your MRI analysis results.
    
    Provides context-aware responses based on the prediction and medical knowledge.
    
    - **session_id**: Session ID from prediction endpoint
    - **message**: Your question or message
    - Returns AI assistant's response with sources
    """
    chat_manager = get_chat_manager()
    
    # Verify session exists
    session = chat_manager.get_session(request.session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session not found or expired: {request.session_id}"
        )
    
    try:
        # Generate response
        response = await chat_manager.chat(request.session_id, request.message)
        
        return ChatResponse(
            session_id=response['session_id'],
            message=response['content'],
            sources=response['sources'],
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat processing failed: {str(e)}"
        )


@router.get(
    "/history/{session_id}",
    response_model=ConversationHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get conversation history",
    responses={
        200: {"description": "Conversation history retrieved"},
        404: {"model": ErrorResponse, "description": "Session not found"}
    }
)
async def get_history(session_id: str) -> ConversationHistoryResponse:
    """
    Retrieve complete conversation history for a session.
    
    - **session_id**: Session identifier
    - Returns all messages and prediction results
    """
    chat_manager = get_chat_manager()
    session = chat_manager.get_session(session_id)
    
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session not found: {session_id}"
        )
    
    session_data = session.to_dict()
    
    return ConversationHistoryResponse(
        session_id=session_data['session_id'],
        messages=session_data['messages'],
        prediction_result=session_data.get('prediction_result'),
        created_at=session_data['created_at'],
        last_updated=session_data['last_updated']
    )


@router.delete(
    "/session/{session_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete chat session",
    responses={
        200: {"description": "Session deleted successfully"},
        404: {"model": ErrorResponse, "description": "Session not found"}
    }
)
async def delete_session(session_id: str) -> JSONResponse:
    """
    Delete a chat session and its history.
    
    - **session_id**: Session identifier
    - Returns success message
    """
    chat_manager = get_chat_manager()
    deleted = chat_manager.delete_session(session_id)
    
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session not found: {session_id}"
        )
    
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"message": f"Session {session_id} deleted successfully"}
    )


@router.get(
    "/tumor-types",
    status_code=status.HTTP_200_OK,
    summary="Get all tumor types",
    responses={200: {"description": "List of tumor types"}}
)
async def get_tumor_types() -> JSONResponse:
    """
    Get list of all tumor types the model can classify.
    
    - Returns list of tumor type names and display names
    """
    predictor = get_predictor()
    class_names = predictor.get_class_names()
    
    # Map internal names to display names
    display_mapping = {
        'glioma_tumor': 'Glioma Tumor',
        'meningioma_tumor': 'Meningioma Tumor',
        'no_tumor': 'No Tumor Detected',
        'pituitary_tumor': 'Pituitary Tumor'
    }
    
    tumor_types = [
        {
            'name': name,
            'display_name': display_mapping.get(name, name.replace('_', ' ').title())
        }
        for name in class_names
    ]
    
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={"tumor_types": tumor_types, "count": len(tumor_types)}
    )