import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn
import time
from typing import List, Optional

from core.rag_engine import RAGEngine

from models.schemas import (
    DocumentInput, DocumentResponse, QueryRequest, QueryResponse,
    ChatRequest, ChatResponse, VectorStoreStats, HealthCheck, ErrorResponse
)
from config import config

# Initialize FastAPI app
app = FastAPI(
    title="RAG Chatbot API",
    description="A Retrieval-Augmented Generation chatbot with real-time data processing",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG engine
rag_engine = RAGEngine()

# Mount static files for frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page"""
    with open("static/index.html", "r") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/documents", response_model=List[DocumentResponse])
async def add_document(document: DocumentInput):
    """Add a document to the knowledge base"""
    try:
        chunks = await rag_engine.add_document(document.text, document.metadata)
        return [
            DocumentResponse(
                id=chunk['id'],
                text=chunk['text'],
                chunk_index=chunk['chunk_index'],
                total_chunks=chunk['total_chunks'],
                metadata=chunk['metadata']
            )
            for chunk in chunks
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """Query the knowledge base and get a response"""
    try:
        result = await rag_engine.query(
            request.query,
            use_hybrid_search=request.use_hybrid_search,
            max_results=request.max_results,
            max_tokens=request.max_tokens
        )
        
        return QueryResponse(
            answer=result['answer'],
            context=result['context'],
            query=result['query'],
            processing_time=result['processing_time'],
            total_documents_searched=result['total_documents_searched']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat conversation"""
    try:
        result = await rag_engine.chat(request.message, request.conversation_history)
        
        return ChatResponse(
            response=result['response'],
            conversation_history=result['conversation_history'],
            processing_time=result['processing_time']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats", response_model=VectorStoreStats)
async def get_stats():
    """Get statistics about the vector store"""
    try:
        stats = rag_engine.get_stats()
        return VectorStoreStats(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health", response_model=HealthCheck)
async def health_check():
    """Check the health of all services"""
    try:
        health = await rag_engine.health_check()
        return HealthCheck(
            status=health['status'],
            timestamp=time.time(),
            services=health['services']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents")
async def clear_knowledge_base():
    """Clear all documents from the knowledge base"""
    try:
        rag_engine.clear_knowledge_base()
        return {"message": "Knowledge base cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a text file and add its content to the knowledge base"""
    try:
        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        
        content = await file.read()
        text = content.decode('utf-8')
        
        metadata = {
            'filename': file.filename,
            'file_size': len(content),
            'upload_time': time.time()
        }
        
        chunks = await rag_engine.add_document(text, metadata)
        
        return {
            "message": f"File uploaded successfully",
            "filename": file.filename,
            "chunks_created": len(chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/batch-upload")
async def batch_upload_documents(documents: List[DocumentInput]):
    """Upload multiple documents at once"""
    try:
        total_chunks = 0
        for doc in documents:
            chunks = await rag_engine.add_document(doc.text, doc.metadata)
            total_chunks += len(chunks)
        
        return {
            "message": f"Batch upload completed successfully",
            "documents_processed": len(documents),
            "total_chunks_created": total_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    return ErrorResponse(
        error="Internal server error",
        detail=str(exc),
        timestamp=time.time()
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )
