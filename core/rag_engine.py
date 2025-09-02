import time
import uuid
from typing import List, Dict, Any, Optional
from utils.text_processor import TextProcessor
from services.embedding_service import EmbeddingService
from services.llm_service import GroqLLMService
from database.vector_store import FAISSVectorStore

class RAGEngine:
    def __init__(self):
        self.text_processor = TextProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = GroqLLMService()
        self.vector_store = FAISSVectorStore()
    
    async def add_document(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Add a document to the knowledge base"""
        try:
            # Generate document ID if not provided
            if not metadata:
                metadata = {}
            if 'id' not in metadata:
                metadata['id'] = str(uuid.uuid4())
            
            # Process document into chunks
            chunks = self.text_processor.process_document(text, metadata)
            
            if not chunks:
                return []
            
            # Generate embeddings for chunks
            chunk_texts = [chunk['text'] for chunk in chunks]
            embeddings = await self.embedding_service.get_embeddings(chunk_texts)
            
            # Add to vector store
            self.vector_store.add_documents(chunks, embeddings)
            
            # Save index
            self.vector_store.save_index()
            
            return chunks
            
        except Exception as e:
            print(f"Error adding document: {e}")
            raise
    
    async def query(self, query: str, use_hybrid_search: bool = True, 
                   max_results: int = 5, max_tokens: int = 1000) -> Dict[str, Any]:
        """Query the knowledge base and generate a response"""
        start_time = time.time()
        
        try:
            # Generate embedding for query
            query_embedding = await self.embedding_service.get_single_embedding(query)
            
            if not query_embedding:
                return {
                    'answer': 'Sorry, I encountered an error processing your query.',
                    'context': [],
                    'query': query,
                    'processing_time': time.time() - start_time,
                    'total_documents_searched': 0
                }
            
            # Extract keywords for hybrid search
            keywords = None
            if use_hybrid_search:
                keywords = self.text_processor.extract_keywords(query)
            
            # Search for relevant documents
            search_results = self.vector_store.search(
                query_embedding, 
                k=max_results, 
                hybrid_search=use_hybrid_search,
                keywords=keywords
            )
            
            # Generate response using LLM
            answer = await self.llm_service.generate_response(
                query, 
                search_results, 
                max_tokens=max_tokens
            )
            
            processing_time = time.time() - start_time
            
            return {
                'answer': answer,
                'context': search_results,
                'query': query,
                'processing_time': processing_time,
                'total_documents_searched': len(self.vector_store.documents)
            }
            
        except Exception as e:
            print(f"Error processing query: {e}")
            return {
                'answer': f'Sorry, I encountered an error: {str(e)}',
                'context': [],
                'query': query,
                'processing_time': time.time() - start_time,
                'total_documents_searched': 0
            }
    
    async def chat(self, message: str, conversation_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Handle chat conversation with context from conversation history"""
        start_time = time.time()
        
        try:
            # Combine current message with conversation history for context
            full_context = message
            if conversation_history:
                # Add recent conversation history to provide context
                recent_history = conversation_history[-5:]  # Last 5 messages
                history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
                full_context = f"Previous conversation:\n{history_text}\n\nCurrent message: {message}"
            
            # Query the knowledge base
            result = await self.query(full_context, use_hybrid_search=True, max_results=5)
            
            # Update conversation history
            if not conversation_history:
                conversation_history = []
            
            conversation_history.append({
                'role': 'user',
                'content': message,
                'timestamp': time.time()
            })
            
            conversation_history.append({
                'role': 'assistant',
                'content': result['answer'],
                'timestamp': time.time()
            })
            
            return {
                'response': result['answer'],
                'conversation_history': conversation_history,
                'processing_time': time.time() - start_time
            }
            
        except Exception as e:
            print(f"Error in chat: {e}")
            return {
                'response': f'Sorry, I encountered an error: {str(e)}',
                'conversation_history': conversation_history or [],
                'processing_time': time.time() - start_time
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system"""
        return self.vector_store.get_stats()
    
    def clear_knowledge_base(self):
        """Clear all documents from the knowledge base"""
        self.vector_store.clear_index()
        self.vector_store.save_index()
    
    async def health_check(self) -> Dict[str, Any]:
        """Check the health of all components"""
        services_status = {}
        
        try:
            # Test embedding service
            test_embedding = await self.embedding_service.get_single_embedding("test")
            services_status['embedding_service'] = 'healthy' if test_embedding else 'unhealthy'
        except Exception as e:
            services_status['embedding_service'] = f'unhealthy: {str(e)}'
        
        try:
            # Test LLM service
            test_response = await self.llm_service.generate_response("test", [])
            services_status['llm_service'] = 'healthy' if test_response else 'unhealthy'
        except Exception as e:
            services_status['llm_service'] = f'unhealthy: {str(e)}'
        
        try:
            # Test vector store
            stats = self.vector_store.get_stats()
            services_status['vector_store'] = 'healthy'
        except Exception as e:
            services_status['vector_store'] = f'unhealthy: {str(e)}'
        
        return {
            'status': 'healthy' if all('healthy' in status for status in services_status.values()) else 'unhealthy',
            'services': services_status,
            'timestamp': time.time()
        }
