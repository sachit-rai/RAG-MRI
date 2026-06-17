"""
Configuration management for the Brain Tumor RAG System.
Handles environment variables and application settings.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
import os 
load_dotenv()
class Settings(BaseSettings):
    """Application configuration with environment variable support."""
    
    # Application
    APP_NAME: str = "Brain Tumor MRI Analysis RAG"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    MODEL_DIR: Path = BASE_DIR / "models"
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    KNOWLEDGE_BASE_PATH: Path = DATA_DIR / "knowledge_base" / "tumor_information.json"
    VECTOR_STORE_PATH: Path = DATA_DIR / "vector_store"
    
    # Model Configuration
    MODEL_PATH: Path = MODEL_DIR / "brain_tumor.pth"
    CLASS_NAMES_PATH: Path = MODEL_DIR / "class_names.json"
    INPUT_SIZE: int = 224
    DEVICE: str = "cpu"  # or "cuda" if available
    
    # RAG Configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    VECTOR_DIM: int = 384  # Dimension for all-MiniLM-L6-v2
    TOP_K_RETRIEVAL: int = 3
    SIMILARITY_THRESHOLD: float = 0.5
    
    # LLM Configuration (Choose your provider)
    LLM_PROVIDER: str = "groq"  # "openai" or "anthropic" or "groq  "
    OPENAI_API_KEY: Optional[str] = None
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY")
    HF_TOKEN: str = None
    LLM_MODEL: str = "llama-3.3-70b-versatile"  # or "claude-3-sonnet-20240229"
    LLM_TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 1000
    
    # Session Management
    SESSION_TIMEOUT: int = 3600  # seconds
    MAX_HISTORY_LENGTH: int = 10
    
    # File Upload
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10 MB
    ALLOWED_EXTENSIONS: set = {".jpg", ".jpeg", ".png", ".dcm"}
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create directories if they don't exist
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()