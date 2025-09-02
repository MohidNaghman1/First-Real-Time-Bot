import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Tuple
from config import config

class FAISSVectorStore:
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index = None
        self.documents = []
        self.metadata = []
        self.index_path = config.FAISS_INDEX_PATH
        self.metadata_path = self.index_path.replace('.index', '_metadata.pkl')
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing index or create a new one"""
        try:
            if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
                # Load existing index
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data['documents']
                    self.metadata = data['metadata']
                print(f"Loaded existing index with {len(self.documents)} documents")
            else:
                # Create new index
                self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
                print("Created new FAISS index")
        except Exception as e:
            print(f"Error loading index: {e}")
            self.index = faiss.IndexFlatIP(self.dimension)
    
    def add_documents(self, documents: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents and their embeddings to the index"""
        if not documents or not embeddings:
            return
        
        # Convert embeddings to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_array)
        
        # Add to index
        self.index.add(embeddings_array)
        
        # Store documents and metadata
        for doc in documents:
            self.documents.append(doc['text'])
            self.metadata.append(doc)
        
        print(f"Added {len(documents)} documents to index")
    
    def search(self, query_embedding: List[float], k: int = 5, 
               hybrid_search: bool = True, keywords: List[str] = None) -> List[Dict[str, Any]]:
        """Search for similar documents using vector similarity and optionally keyword matching"""
        if not self.documents:
            return []
        
        # Convert query embedding to numpy array and normalize
        query_array = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_array)
        
        # Vector similarity search
        scores, indices = self.index.search(query_array, min(k * 2, len(self.documents)))
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.documents):
                result = {
                    'text': self.documents[idx],
                    'metadata': self.metadata[idx],
                    'score': float(score),
                    'index': int(idx)
                }
                results.append(result)
        
        # Hybrid search: combine vector similarity with keyword matching
        if hybrid_search and keywords:
            results = self._hybrid_search(results, keywords, k)
        
        return results[:k]
    
    def _hybrid_search(self, vector_results: List[Dict[str, Any]], 
                      keywords: List[str], k: int) -> List[Dict[str, Any]]:
        """Combine vector similarity with keyword matching"""
        if not keywords:
            return vector_results[:k]
        
        # Score documents based on keyword presence
        keyword_scores = {}
        for result in vector_results:
            text = result['text'].lower()
            keyword_count = sum(1 for keyword in keywords if keyword.lower() in text)
            keyword_scores[result['index']] = keyword_count / len(keywords)
        
        # Combine scores (vector similarity + keyword score)
        for result in vector_results:
            keyword_score = keyword_scores.get(result['index'], 0)
            # Combine scores (you can adjust weights)
            combined_score = 0.7 * result['score'] + 0.3 * keyword_score
            result['combined_score'] = combined_score
            result['keyword_score'] = keyword_score
        
        # Sort by combined score
        results_sorted = sorted(vector_results, key=lambda x: x['combined_score'], reverse=True)
        return results_sorted[:k]
    
    def save_index(self):
        """Save the index and metadata to disk"""
        try:
            faiss.write_index(self.index, self.index_path)
            metadata_data = {
                'documents': self.documents,
                'metadata': self.metadata
            }
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata_data, f)
            print(f"Saved index with {len(self.documents)} documents")
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        return {
            'total_documents': len(self.documents),
            'index_size': self.index.ntotal if self.index else 0,
            'dimension': self.dimension
        }
    
    def clear_index(self):
        """Clear all documents from the index"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        self.metadata = []
        print("Cleared index")
