from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class DocumentInput(BaseModel):
    text: str = Field(..., description="The text content to be processed")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata for the document")

class DocumentResponse(BaseModel):
    id: str
    text: str
    chunk_index: int
    total_chunks: int
    metadata: Dict[str, Any]

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's question or query")
    use_hybrid_search: bool = Field(default=True, description="Whether to use hybrid search")
    max_results: int = Field(default=5, description="Maximum number of results to return")
    max_tokens: int = Field(default=1000, description="Maximum tokens for response generation")

class SearchResult(BaseModel):
    text: str
    metadata: Dict[str, Any]
    score: float
    index: int
    combined_score: Optional[float] = None
    keyword_score: Optional[float] = None

class QueryResponse(BaseModel):
    answer: str
    context: List[SearchResult]
    query: str
    processing_time: float
    total_documents_searched: int

class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the message sender (user/assistant)")
    content: str = Field(..., description="Content of the message")
    timestamp: datetime = Field(default_factory=datetime.now)

class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message")
    conversation_history: Optional[List[ChatMessage]] = Field(default=None, description="Previous conversation messages")

class ChatResponse(BaseModel):
    response: str
    conversation_history: List[ChatMessage]
    processing_time: float

class VectorStoreStats(BaseModel):
    total_documents: int
    index_size: int
    dimension: int

class HealthCheck(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, str]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
