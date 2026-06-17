"""
Main FastAPI application for Brain Tumor MRI Analysis RAG System.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.api.routes import router
from app.api.schemas import HealthResponse, ErrorResponse
from app.models.predictor import get_predictor
from app.rag.vector_store import get_vector_store
from app.utils.chat_manager import get_chat_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Handles resource initialization and cleanup.
    """
    # Startup: Load models and initialize services
    logger.info("Starting Brain Tumor MRI Analysis RAG System...")
    
    try:
        # Initialize prediction model
        logger.info("Loading prediction model...")
        predictor = get_predictor()
        logger.info(f"✓ Model loaded: {predictor.num_classes} classes")
        
        # Initialize vector store
        logger.info("Loading vector store...")
        vector_store = get_vector_store()
        stats = vector_store.get_stats()
        logger.info(f"✓ Vector store loaded: {stats['total_vectors']} documents")
        
        # Initialize chat manager
        logger.info("Initializing chat manager...")
        chat_manager = get_chat_manager()
        logger.info("✓ Chat manager ready")
        
        logger.info("=" * 60)
        logger.info(f"🚀 {settings.APP_NAME} v{settings.VERSION} is ready!")
        logger.info(f"📊 Device: {settings.DEVICE}")
        logger.info(f"🤖 LLM Provider: {settings.LLM_PROVIDER}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise
    
    yield
    
    # Shutdown: Cleanup resources
    logger.info("Shutting down...")
    logger.info("Goodbye!")


# Create FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    description="""
    Brain Tumor MRI Analysis System with RAG-powered Chat Assistant
    
    ## Features
    
    * 🧠 **MRI Analysis**: Upload brain MRI scans for tumor classification
    * 💬 **AI Chat**: Discuss results with an intelligent medical assistant
    * 📚 **Medical Knowledge**: Access comprehensive tumor information
    * 🔍 **RAG System**: Context-aware responses using retrieval-augmented generation
    
    ## Tumor Types Detected
    
    - Glioma Tumor
    - Meningioma Tumor
    - Pituitary Tumor
    - No Tumor (Normal)
    
    ## Workflow
    
    1. Upload MRI scan to `/api/v1/predict`
    2. Receive prediction and session ID
    3. Ask questions via `/api/v1/chat` using the session ID
    4. Get context-aware medical information
    
    **Disclaimer**: This is an AI-powered screening tool for educational and research purposes.
    Always consult qualified healthcare professionals for medical diagnosis and treatment.
    """,
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include API routes
app.include_router(router)


# Health check endpoint
@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["System"],
    summary="Health check endpoint"
)
async def health_check() -> HealthResponse:
    """
    Check if the service is healthy and all components are loaded.
    
    Returns system status and component availability.
    """
    try:
        # Check if predictor is loaded
        predictor = get_predictor()
        model_loaded = predictor.model is not None
        
        # Check if vector store is loaded
        vector_store = get_vector_store()
        vector_store_loaded = vector_store.index.ntotal > 0
        
        return HealthResponse(
            status="healthy",
            version=settings.VERSION,
            model_loaded=model_loaded,
            vector_store_loaded=vector_store_loaded
        )
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            version=settings.VERSION,
            model_loaded=False,
            vector_store_loaded=False
        )


# Root endpoint
@app.get(
    "/",
    tags=["System"],
    summary="API information"
)
async def root() -> JSONResponse:
    """
    Get basic API information and documentation links.
    """
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "name": settings.APP_NAME,
            "version": settings.VERSION,
            "description": "Brain Tumor MRI Analysis with RAG Chat",
            "documentation": {
                "swagger_ui": "/docs",
                "redoc": "/redoc"
            },
            "endpoints": {
                "predict": "/api/v1/predict",
                "chat": "/api/v1/chat",
                "history": "/api/v1/history/{session_id}",
                "health": "/health"
            },
            "status": "operational"
        }
    )


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle uncaught exceptions gracefully."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An unexpected error occurred",
            "status_code": 500
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level="info"
    )