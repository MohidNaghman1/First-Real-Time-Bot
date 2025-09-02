import groq
from typing import List, Dict, Any
from config import config

class GroqLLMService:
    def __init__(self):
        self.client = groq.Groq(api_key=config.GROQ_API_KEY)
        self.model = config.LLM_MODEL
    
    async def generate_response(self, query: str, context: List[Dict[str, Any]], 
                              max_tokens: int = 1000) -> str:
        """Generate a response using Groq LLM with retrieved context"""
        try:
            # Prepare context from retrieved documents
            context_text = self._prepare_context(context)
            
            # Create the prompt
            prompt = self._create_prompt(query, context_text)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant that answers questions based on the provided context. Always provide accurate and relevant information based on the context given. If the context doesn't contain enough information to answer the question, say so clearly."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"Error generating response with Groq: {e}")
            return self._fallback_response(query, context)
    
    def _prepare_context(self, context: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved documents"""
        if not context:
            return "No relevant context found."
        
        context_parts = []
        for i, doc in enumerate(context, 1):
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            score = doc.get('score', 0)
            
            context_part = f"Document {i} (Relevance: {score:.3f}):\n{text}\n"
            if metadata:
                context_part += f"Metadata: {metadata}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create a prompt for the LLM"""
        prompt = f"""Based on the following context, please answer the user's question. If the context doesn't contain enough information to provide a complete answer, please say so.

Context:
{context}

User Question: {query}

Please provide a comprehensive and accurate answer based on the context provided."""
        
        return prompt
    
    def _fallback_response(self, query: str, context: List[Dict[str, Any]]) -> str:
        """Fallback response when Groq API fails"""
        if not context:
            return "I apologize, but I don't have enough information to answer your question. Please try providing more context or rephrasing your question."
        
        # Simple template-based response
        context_text = "\n".join([doc.get('text', '')[:200] + "..." for doc in context[:3]])
        
        return f"""Based on the available information, here's what I found:

{context_text}

This is a simplified response due to technical limitations. For a more detailed answer, please try again later."""
    
    async def generate_summary(self, text: str, max_tokens: int = 500) -> str:
        """Generate a summary of the given text"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant that creates concise summaries of text."
                    },
                    {
                        "role": "user",
                        "content": f"Please provide a concise summary of the following text:\n\n{text}"
                    }
                ],
                max_tokens=max_tokens,
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"Error generating summary: {e}")
            return text[:200] + "..." if len(text) > 200 else text
