#!/usr/bin/env python3
"""
RAG Chatbot Startup Script
"""

import os
import sys
import uvicorn
from config import config

def main():
    """Main startup function"""
    print("🚀 Starting RAG Chatbot...")
    print(f"📡 Server will be available at: http://localhost:{config.PORT}")
    print(f"📚 API Documentation: http://localhost:{config.PORT}/docs")
    print(f"🌐 Web Interface: http://localhost:{config.PORT}")
    print("-" * 50)
    
    # Check if API keys are set
    if config.GEMINI_API_KEY == "your_gemini_api_key_here":
        print("⚠️  Warning: GEMINI_API_KEY not set in .env file")
        print("   Please add your Gemini API key to the .env file")
    
    if config.GROQ_API_KEY == "your_groq_api_key_here":
        print("⚠️  Warning: GROQ_API_KEY not set in .env file")
        print("   Please add your Groq API key to the .env file")
    
    print("-" * 50)
    
    try:
        uvicorn.run(
            "main:app",
            host=config.HOST,
            port=config.PORT,
            reload=config.DEBUG,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Shutting down RAG Chatbot...")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
