#!/usr/bin/env python3
"""
Setup verification script for RAG Chatbot
"""

import os
import sys
from dotenv import load_dotenv

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'fastapi', 'uvicorn', 'google-generativeai', 
        'groq', 'faiss-cpu', 'numpy', 'pydantic'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} - Not installed")
    
    return missing_packages

def check_api_keys():
    """Check if API keys are configured"""
    load_dotenv()
    
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    groq_key = os.getenv("GROQ_API_KEY", "")
    
    print("\n🔑 API Keys Check:")
    
    if gemini_key and gemini_key != "your_gemini_api_key_here":
        print("✅ Gemini API Key: Configured")
    else:
        print("❌ Gemini API Key: Not configured or using placeholder")
    
    if groq_key and groq_key != "your_groq_api_key_here":
        print("✅ Groq API Key: Configured")
    else:
        print("❌ Groq API Key: Not configured or using placeholder")
    
    return bool(gemini_key and groq_key)

def test_imports():
    """Test if all modules can be imported"""
    print("\n📦 Module Import Test:")
    
    try:
        from core.rag_engine import RAGEngine
        print("✅ RAG Engine")
    except Exception as e:
        print(f"❌ RAG Engine: {e}")
        return False
    
    try:
        from services.embedding_service import EmbeddingService
        print("✅ Embedding Service")
    except Exception as e:
        print(f"❌ Embedding Service: {e}")
        return False
    
    try:
        from services.llm_service import GroqLLMService
        print("✅ LLM Service")
    except Exception as e:
        print(f"❌ LLM Service: {e}")
        return False
    
    return True

def main():
    """Main setup check function"""
    print("🔍 RAG Chatbot Setup Verification\n")
    
    print("📦 Dependencies Check:")
    missing = check_dependencies()
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    # Check API keys
    api_keys_ok = check_api_keys()
    
    # Test imports
    imports_ok = test_imports()
    
    print("\n" + "="*50)
    
    if missing:
        print("❌ Setup incomplete - install missing packages")
    elif not api_keys_ok:
        print("⚠️  Setup incomplete - configure API keys in .env file")
    elif not imports_ok:
        print("❌ Setup incomplete - module import errors")
    else:
        print("✅ Setup complete! Ready to run the RAG chatbot")
        print("\nNext steps:")
        print("1. Run: python run.py")
        print("2. Open: http://localhost:8000")
    
    return missing == [] and api_keys_ok and imports_ok

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
