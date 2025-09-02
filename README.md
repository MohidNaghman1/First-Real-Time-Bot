# RAG Chatbot - AI Knowledge Assistant

A powerful Retrieval-Augmented Generation (RAG) chatbot system that processes live data in real-time, uses Gemini for embeddings, stores data in FAISS vector database, performs hybrid search, and generates responses using Groq LLM.

## 🚀 Features

- **Real-time Data Processing**: Process and chunk documents on-the-fly
- **Gemini Embeddings**: High-quality embeddings using Google's Gemini API
- **FAISS Vector Database**: Fast and efficient similarity search
- **Hybrid Search**: Combines vector similarity with keyword matching
- **Groq LLM**: Fast response generation using Groq's API
- **Modern Web Interface**: Beautiful, responsive frontend
- **RESTful API**: Complete FastAPI backend with comprehensive endpoints
- **File Upload Support**: Upload text files directly through the interface
- **Conversation History**: Maintains context across chat sessions

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   FastAPI       │    │   RAG Engine    │
│   (HTML/JS)     │◄──►│   Backend       │◄──►│   (Core Logic)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   Gemini API    │    │   Groq API      │
                       │   (Embeddings)  │    │   (LLM)         │
                       └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │   FAISS Vector  │
                       │   Database      │
                       └─────────────────┘
```

## 📋 Prerequisites

- Python 3.8+
- Gemini API key
- Groq API key

## 🛠️ Installation

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd rag-chatbot
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**

   Create a `.env` file in the root directory:

   ```env
   # API Keys
   GEMINI_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here

   # Database Configuration
   FAISS_INDEX_PATH=./vector_db/faiss_index
   CHUNK_SIZE=1000
   CHUNK_OVERLAP=200

   # Model Configuration
   EMBEDDING_MODEL=text-embedding-004
   LLM_MODEL=llama-3.3-70b-versatile

   # Server Configuration
   HOST=127.0.0.1
   PORT=8000
   DEBUG=True
   ```

4. **Run the application**

   ```bash
   python main.py
   ```

5. **Access the application**
   - Web Interface: http://localhost:8000
   - API Documentation: http://localhost:8000/docs

## 🔧 Configuration

### Environment Variables

| Variable           | Description               | Default                   |
| ------------------ | ------------------------- | ------------------------- |
| `GEMINI_API_KEY`   | Your Gemini API key       | Required                  |
| `GROQ_API_KEY`     | Your Groq API key         | Required                  |
| `FAISS_INDEX_PATH` | Path to store FAISS index | `./vector_db/faiss_index` |
| `CHUNK_SIZE`       | Size of text chunks       | `1000`                    |
| `CHUNK_OVERLAP`    | Overlap between chunks    | `200`                     |
| `EMBEDDING_MODEL`  | Gemini embedding model    | `text-embedding-004`      |
| `LLM_MODEL`        | Groq LLM model            | `llama-3.3-70b-versatile` |
| `HOST`             | Server host               | `127.0.0.1`               |
| `PORT`             | Server port               | `8000`                    |
| `DEBUG`            | Debug mode                | `True`                    |

## 📚 API Endpoints

### Document Management

- `POST /api/documents` - Add a document to the knowledge base
- `POST /api/upload` - Upload a text file
- `POST /api/batch-upload` - Upload multiple documents
- `DELETE /api/documents` - Clear all documents

### Query & Chat

- `POST /api/query` - Query the knowledge base
- `POST /api/chat` - Chat with conversation history

### System

- `GET /api/stats` - Get system statistics
- `GET /api/health` - Health check
- `GET /` - Web interface

## 🎯 Usage Examples

### Adding a Document via API

```python
import requests

# Add a document
response = requests.post('http://localhost:8000/api/documents', json={
    'text': 'Your document text here...',
    'metadata': {
        'source': 'manual',
        'category': 'general'
    }
})

print(response.json())
```

### Querying the Knowledge Base

```python
# Query the knowledge base
response = requests.post('http://localhost:8000/api/query', json={
    'query': 'What is the main topic?',
    'use_hybrid_search': True,
    'max_results': 5,
    'max_tokens': 1000
})

result = response.json()
print(f"Answer: {result['answer']}")
print(f"Processing time: {result['processing_time']:.2f}s")
```

### Chat Interface

```python
# Start a chat conversation
response = requests.post('http://localhost:8000/api/chat', json={
    'message': 'Hello, can you help me?',
    'conversation_history': []
})

result = response.json()
print(f"Response: {result['response']}")
```

## 🌐 Web Interface

The web interface provides:

- **Document Upload**: Add text directly or upload files
- **Chat Interface**: Interactive conversation with the AI
- **System Statistics**: Monitor document count and index size
- **Real-time Processing**: See processing status and results

### Features:

- Drag & drop file upload
- Real-time chat with typing indicators
- System health monitoring
- Responsive design for mobile devices

## 🔍 How It Works

1. **Document Processing**: Text is cleaned and split into overlapping chunks
2. **Embedding Generation**: Gemini API creates embeddings for each chunk
3. **Vector Storage**: FAISS stores embeddings for fast similarity search
4. **Query Processing**: User queries are embedded and searched
5. **Hybrid Search**: Combines vector similarity with keyword matching
6. **Response Generation**: Groq LLM generates responses based on retrieved context

## 🚀 Performance Features

- **Asynchronous Processing**: Non-blocking operations for better performance
- **Caching**: FAISS index is cached for faster subsequent queries
- **Batch Processing**: Support for uploading multiple documents
- **Error Handling**: Graceful fallbacks and comprehensive error messages

## 🔧 Development

### Project Structure

```
rag-chatbot/
├── main.py                 # FastAPI application
├── config.py              # Configuration management
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── core/
│   ├── __init__.py
│   └── rag_engine.py     # Main RAG orchestration
├── services/
│   ├── __init__.py
│   ├── embedding_service.py  # Gemini embeddings
│   └── llm_service.py        # Groq LLM
├── database/
│   ├── __init__.py
│   └── vector_store.py   # FAISS vector database
├── utils/
│   ├── __init__.py
│   └── text_processor.py # Text processing utilities
├── models/
│   ├── __init__.py
│   └── schemas.py        # Pydantic models
└── static/
    └── index.html        # Web interface
```

### Adding New Features

1. **New Embedding Model**: Modify `services/embedding_service.py`
2. **New LLM Provider**: Update `services/llm_service.py`
3. **New Vector Database**: Extend `database/vector_store.py`
4. **New API Endpoints**: Add to `main.py`

## 🐛 Troubleshooting

### Common Issues

1. **API Key Errors**

   - Ensure your `.env` file contains valid API keys
   - Check API key permissions and quotas

2. **FAISS Index Issues**

   - Delete the `vector_db` directory to reset the index
   - Ensure sufficient disk space

3. **Memory Issues**

   - Reduce `CHUNK_SIZE` in configuration
   - Process documents in smaller batches

4. **Performance Issues**
   - Use smaller embedding dimensions
   - Optimize chunk overlap settings

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For support and questions:

- Create an issue in the repository
- Check the API documentation at `/docs`
- Review the troubleshooting section

## 🔮 Future Enhancements

- [ ] Support for more file formats (PDF, DOCX)
- [ ] Multi-language support
- [ ] Advanced filtering and search options
- [ ] User authentication and document sharing
- [ ] Real-time collaboration features
- [ ] Advanced analytics and insights
- [ ] Integration with external data sources
