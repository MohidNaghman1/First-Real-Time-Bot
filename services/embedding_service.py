import google.generativeai as genai
import numpy as np
from typing import List, Dict, Any
from config import config

class EmbeddingService:
    def __init__(self):
        genai.configure(api_key=config.GEMINI_API_KEY)
    
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts using Gemini"""
        try:
            embeddings = []
            for text in texts:
                # Use Gemini's embedding model with correct API
                response = genai.embed_content(
                    model="models/text-embedding-004",
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(response['embedding'])
            
            return embeddings
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            # Fallback to a simple embedding (not recommended for production)
            return self._fallback_embedding(texts)
    
    def _fallback_embedding(self, texts: List[str]) -> List[List[float]]:
        """Simple fallback embedding method"""
        embeddings = []
        for text in texts:
            # Create a simple hash-based embedding
            import hashlib
            hash_obj = hashlib.md5(text.encode())
            hash_hex = hash_obj.hexdigest()
            # Convert hex to float array
            embedding = [float(int(hash_hex[i:i+2], 16)) / 255.0 for i in range(0, 32, 2)]
            # Pad or truncate to 768 dimensions
            if len(embedding) < 768:
                embedding.extend([0.0] * (768 - len(embedding)))
            else:
                embedding = embedding[:768]
            embeddings.append(embedding)
        return embeddings
    
    async def get_single_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            # Use Gemini's embedding model with correct API for single text
            response = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_query"
            )
            return response['embedding']
        except Exception as e:
            print(f"Error generating single embedding: {e}")
            embeddings = await self.get_embeddings([text])
            return embeddings[0] if embeddings else []
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
