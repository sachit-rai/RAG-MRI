"""
Embedding generation for RAG system.
Uses sentence-transformers for text encoding.
"""

import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingGenerator:
    """
    Generates embeddings for text using sentence transformers.
    Singleton pattern for efficient model reuse.
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize embedding model.
        
        Args:
            model_name: Name of sentence-transformer model to use
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def encode(self, texts: Union[str, List[str]], 
               normalize: bool = True) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text string or list of text strings
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            Numpy array of embeddings, shape (n_texts, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )
        
        return np.array(embeddings, dtype=np.float32)
    
    def encode_batch(self, texts: List[str], batch_size: int = 32,
                    normalize: bool = True) -> np.ndarray:
        """
        Generate embeddings for large batches of text efficiently.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            Numpy array of embeddings
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=len(texts) > 100
        )
        
        return np.array(embeddings, dtype=np.float32)
    
    def get_dimension(self) -> int:
        """Get embedding vector dimension."""
        return self.embedding_dim


# Global embedding generator instance
_embedding_generator = None


def get_embedding_generator() -> EmbeddingGenerator:
    """
    Get or create global embedding generator instance.
    Uses singleton pattern to avoid reloading model.
    
    Returns:
        EmbeddingGenerator instance
    """
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    return _embedding_generator