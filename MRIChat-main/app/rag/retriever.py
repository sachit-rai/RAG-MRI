"""
RAG retrieval system for context-aware responses.
Combines prediction results with medical knowledge.
"""

from typing import List, Dict, Optional
import numpy as np

from app.config import settings
from app.rag.embeddings import get_embedding_generator
from app.rag.vector_store import get_vector_store


class RAGRetriever:
    """
    Retrieval-Augmented Generation system for brain tumor analysis.
    Retrieves relevant medical information based on queries and predictions.
    """
    
    def __init__(self):
        """Initialize retriever with vector store and embeddings."""
        self.vector_store = get_vector_store()
        self.embedding_gen = get_embedding_generator()
    
    def retrieve(self, query: str, prediction_result: Optional[Dict] = None,
                top_k: int = None) -> List[Dict]:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: User's question or query text
            prediction_result: Optional prediction result to provide context
            top_k: Number of documents to retrieve (default from settings)
            
        Returns:
            List of relevant document dictionaries with metadata and content
        """
        k = top_k or settings.TOP_K_RETRIEVAL
        
        # Build enhanced query incorporating prediction context
        enhanced_query = self._enhance_query(query, prediction_result)
        
        # Generate query embedding
        query_embedding = self.embedding_gen.encode(enhanced_query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)
        
        # Filter by similarity threshold
        filtered_results = []
        for metadata, distance in results:
            # Convert L2 distance to similarity score (lower is better)
            similarity = 1.0 / (1.0 + distance)
            
            if similarity >= settings.SIMILARITY_THRESHOLD:
                filtered_results.append({
                    'metadata': metadata,
                    'similarity': similarity,
                    'distance': distance
                })
        
        return filtered_results
    
    def _enhance_query(self, query: str, prediction_result: Optional[Dict]) -> str:
        """
        Enhance query with prediction context.
        
        Args:
            query: Original user query
            prediction_result: Prediction results if available
            
        Returns:
            Enhanced query string
        """
        if prediction_result is None:
            return query
        
        # Add predicted tumor type to query for better retrieval
        predicted_class = prediction_result.get('predicted_class', '')
        enhanced = f"Question about {predicted_class}: {query}"
        
        return enhanced
    
    def retrieve_tumor_specific_info(self, tumor_type: str, 
                                    info_types: List[str] = None) -> List[Dict]:
        """
        Retrieve specific information about a tumor type.
        
        Args:
            tumor_type: Name of tumor type (e.g., 'glioma_tumor')
            info_types: Specific info types to retrieve 
                       (e.g., ['treatment', 'symptoms'])
            
        Returns:
            List of relevant documents
        """
        # Build targeted query
        if info_types:
            query = f"{tumor_type} " + " ".join(info_types)
        else:
            query = tumor_type
        
        # Retrieve with high k to get all relevant info
        results = self.retrieve(query, top_k=10)
        
        # Filter by tumor type and info type if specified
        filtered = []
        for result in results:
            meta = result['metadata']
            if meta.get('tumor_name') == tumor_type:
                if info_types is None or meta.get('type') in info_types:
                    filtered.append(result)
        
        return filtered
    
    def format_context(self, retrieved_docs: List[Dict]) -> str:
        """
        Format retrieved documents into context string for LLM.
        
        Args:
            retrieved_docs: List of retrieved document dictionaries
            
        Returns:
            Formatted context string
        """
        if not retrieved_docs:
            return "No specific information found in knowledge base."
        
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            meta = doc['metadata']
            context_parts.append(
                f"[Source {i}] Type: {meta.get('type', 'unknown')}\n"
                f"Relevance: {doc['similarity']:.2f}"
            )
        
        return "\n\n".join(context_parts)
    
    def get_comprehensive_tumor_info(self, tumor_type: str) -> Dict[str, List[Dict]]:
        """
        Get comprehensive information about a tumor type organized by category.
        
        Args:
            tumor_type: Name of tumor type
            
        Returns:
            Dictionary mapping info types to document lists
        """
        info_categories = [
            'tumor_description',
            'characteristics', 
            'symptoms',
            'treatment',
            'prognosis'
        ]
        
        results = {}
        for category in info_categories:
            docs = self.retrieve_tumor_specific_info(tumor_type, [category])
            if docs:
                results[category] = docs
        
        return results


# Global retriever instance
_retriever = None


def get_retriever() -> RAGRetriever:
    """
    Get or create global retriever instance.
    
    Returns:
        RAGRetriever instance
    """
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
    return _retriever