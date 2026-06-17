"""
FAISS-based vector store for efficient similarity search.
Manages embedding storage and retrieval for RAG system.
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import faiss

from app.config import settings
from app.rag.embeddings import get_embedding_generator


class VectorStore:
    """
    FAISS-based vector store for document embeddings.
    Supports adding, searching, and persisting embeddings.
    """
    
    def __init__(self, dimension: int = None, index_type: str = "flat"):
        """
        Initialize vector store.
        
        Args:
            dimension: Embedding vector dimension
            index_type: Type of FAISS index ('flat' or 'ivf')
        """
        self.dimension = dimension or settings.VECTOR_DIM
        self.index_type = index_type
        
        # Initialize FAISS index
        if index_type == "flat":
            # L2 distance for flat index
            self.index = faiss.IndexFlatL2(self.dimension)
        elif index_type == "ivf":
            # Inverted file index for large datasets
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Store metadata for each vector
        self.metadata = []
        self.id_to_idx = {}
        self.next_id = 0
    
    def add(self, embeddings: np.ndarray, metadata: List[Dict]) -> List[int]:
        """
        Add embeddings with metadata to the store.
        
        Args:
            embeddings: Numpy array of shape (n, dimension)
            metadata: List of metadata dicts, one per embedding
            
        Returns:
            List of assigned IDs
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match metadata entries")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} "
                           f"doesn't match index dimension {self.dimension}")
        
        # Train index if needed (for IVF)
        if isinstance(self.index, faiss.IndexIVFFlat) and not self.index.is_trained:
            self.index.train(embeddings)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store metadata and create ID mapping
        ids = []
        for meta in metadata:
            doc_id = self.next_id
            self.metadata.append(meta)
            self.id_to_idx[doc_id] = len(self.metadata) - 1
            ids.append(doc_id)
            self.next_id += 1
        
        return ids
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for similar embeddings.
        
        Args:
            query_embedding: Query vector of shape (1, dimension) or (dimension,)
            k: Number of nearest neighbors to return
            
        Returns:
            List of (metadata, distance) tuples
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        # Retrieve metadata for results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((self.metadata[idx], float(dist)))
        
        return results
    
    def save(self, path: Path = None) -> None:
        """
        Save index and metadata to disk.
        
        Args:
            path: Directory to save files (default: settings.VECTOR_STORE_PATH)
        """
        save_path = path or settings.VECTOR_STORE_PATH
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_file = save_path / "faiss.index"
        faiss.write_index(self.index, str(index_file))
        
        # Save metadata
        metadata_file = save_path / "metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'id_to_idx': self.id_to_idx,
                'next_id': self.next_id,
                'dimension': self.dimension,
                'index_type': self.index_type
            }, f)
        
        print(f"Vector store saved to {save_path}")
    
    @classmethod
    def load(cls, path: Path = None) -> 'VectorStore':
        """
        Load index and metadata from disk.
        
        Args:
            path: Directory containing saved files
            
        Returns:
            VectorStore instance
        """
        load_path = path or settings.VECTOR_STORE_PATH
        
        # Load FAISS index
        index_file = load_path / "faiss.index"
        if not index_file.exists():
            raise FileNotFoundError(f"Index file not found: {index_file}")
        
        index = faiss.read_index(str(index_file))
        
        # Load metadata
        metadata_file = load_path / "metadata.pkl"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        with open(metadata_file, 'rb') as f:
            data = pickle.load(f)
        
        # Create instance and restore state
        store = cls(dimension=data['dimension'], index_type=data['index_type'])
        store.index = index
        store.metadata = data['metadata']
        store.id_to_idx = data['id_to_idx']
        store.next_id = data['next_id']
        
        print(f"Vector store loaded from {load_path} with {len(store.metadata)} documents")
        return store
    
    def clear(self) -> None:
        """Clear all vectors and metadata."""
        self.index.reset()
        self.metadata = []
        self.id_to_idx = {}
        self.next_id = 0
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'metadata_count': len(self.metadata)
        }


def initialize_knowledge_base(knowledge_base_path: Path = None) -> VectorStore:
    """
    Initialize vector store with tumor knowledge base.
    
    Args:
        knowledge_base_path: Path to knowledge base JSON file
        
    Returns:
        Initialized VectorStore
    """
    kb_path = knowledge_base_path or settings.KNOWLEDGE_BASE_PATH
    
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {kb_path}")
    
    print(f"Initializing knowledge base from {kb_path}")
    
    # Load knowledge base
    with open(kb_path, 'r') as f:
        kb_data = json.load(f)
    
    # Prepare documents for embedding
    documents = []
    metadata = []
    
    # Process tumor types
    for tumor in kb_data.get('tumor_types', []):
        # Main description
        doc_text = f"Tumor Type: {tumor['display_name']}\n\n{tumor['description']}"
        documents.append(doc_text)
        metadata.append({
            'type': 'tumor_description',
            'tumor_name': tumor['name'],
            'display_name': tumor['display_name']
        })
        
        # Characteristics
        if tumor.get('characteristics'):
            char_text = f"Characteristics of {tumor['display_name']}:\n" + \
                       "\n".join(f"- {c}" for c in tumor['characteristics'])
            documents.append(char_text)
            metadata.append({
                'type': 'characteristics',
                'tumor_name': tumor['name'],
                'display_name': tumor['display_name']
            })
        
        # Treatment options
        if tumor.get('treatment_options'):
            treatment_text = f"Treatment options for {tumor['display_name']}:\n" + \
                           "\n".join(f"- {t}" for t in tumor['treatment_options'])
            documents.append(treatment_text)
            metadata.append({
                'type': 'treatment',
                'tumor_name': tumor['name'],
                'display_name': tumor['display_name']
            })
        
        # Symptoms
        if tumor.get('symptoms'):
            symptom_text = f"Symptoms of {tumor['display_name']}:\n" + \
                          "\n".join(f"- {s}" for s in tumor['symptoms'])
            documents.append(symptom_text)
            metadata.append({
                'type': 'symptoms',
                'tumor_name': tumor['name'],
                'display_name': tumor['display_name']
            })
        
        # Prognosis
        if tumor.get('prognosis'):
            prog_text = f"Prognosis for {tumor['display_name']}: {tumor['prognosis']}"
            documents.append(prog_text)
            metadata.append({
                'type': 'prognosis',
                'tumor_name': tumor['name'],
                'display_name': tumor['display_name']
            })
    
    # Process general information
    general_info = kb_data.get('general_information', {})
    for key, value in general_info.items():
        if isinstance(value, str):
            documents.append(f"{key.replace('_', ' ').title()}: {value}")
            metadata.append({'type': 'general_info', 'topic': key})
        elif isinstance(value, list):
            doc_text = f"{key.replace('_', ' ').title()}:\n" + \
                      "\n".join(f"- {item}" for item in value)
            documents.append(doc_text)
            metadata.append({'type': 'general_info', 'topic': key})
    
    # Generate embeddings
    print(f"Generating embeddings for {len(documents)} documents...")
    embedding_gen = get_embedding_generator()
    embeddings = embedding_gen.encode_batch(documents)
    
    # Create vector store
    vector_store = VectorStore(dimension=embedding_gen.get_dimension())
    vector_store.add(embeddings, metadata)
    
    # Save to disk
    vector_store.save()
    
    print(f"Knowledge base initialized with {len(documents)} documents")
    return vector_store


# Global vector store instance
_vector_store = None


def get_vector_store() -> VectorStore:
    """
    Get or create global vector store instance.
    
    Returns:
        VectorStore instance
    """
    global _vector_store
    if _vector_store is None:
        try:
            _vector_store = VectorStore.load()
        except FileNotFoundError:
            print("Vector store not found, initializing new one...")
            _vector_store = initialize_knowledge_base()
    return _vector_store


if __name__ == "__main__":
    # Command-line interface for initialization
    import argparse
    
    parser = argparse.ArgumentParser(description="Manage vector store")
    parser.add_argument('--init', action='store_true', 
                       help='Initialize knowledge base')
    parser.add_argument('--stats', action='store_true',
                       help='Show vector store statistics')
    
    args = parser.parse_args()
    
    if args.init:
        store = initialize_knowledge_base()
        print("Vector store initialized successfully")
    elif args.stats:
        store = get_vector_store()
        stats = store.get_stats()
        print("\nVector Store Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    else:
        parser.print_help()