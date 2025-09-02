#!/usr/bin/env python3
"""
Test script for Gemini embedding API
"""

import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_embedding():
    """Test the Gemini embedding API"""
    
    # Configure API key
    api_key = os.getenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    genai.configure(api_key=api_key)
    
    # Test text
    text = "Artificial Intelligence is transforming the world."
    
    try:
        # Generate embedding using the correct API
        response = genai.embed_content(
            model="models/text-embedding-004",  # Embedding model
            content=text,
            task_type="retrieval_document"
        )
        
        embedding = response['embedding']
        print(f"✅ Successfully generated embedding!")
        print(f"📝 Text: {text}")
        print(f"📊 Embedding dimension: {len(embedding)}")
        print(f"🔢 First 5 values: {embedding[:5]}")
        
        return embedding
        
    except Exception as e:
        print(f"❌ Error generating embedding: {e}")
        return None

def test_groq_model():
    """Test information about Groq model"""
    print("\n🤖 Groq Model Information:")
    print("Model: llama-3.3-70b-versatile")
    print("Provider: Groq")
    print("Use case: Fast text generation for RAG responses")

if __name__ == "__main__":
    print("🧪 Testing Gemini Embedding API\n")
    
    # Test embedding
    embedding = test_embedding()
    
    # Test Groq info
    test_groq_model()
    
    print("\n✨ Test completed!")
