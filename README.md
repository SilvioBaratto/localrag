# LocalRAG

A fully local RAG (Retrieval-Augmented Generation) system for privacy-preserving document search and question answering. Run it from any project directory to index and query your documents using local LLMs.

## Features

- **100% Local and Private**: All processing happens on your machine - no data ever leaves your computer
- **Multi-Format Support**: PDF, Word, PowerPoint, Excel, Markdown, HTML, and text files
- **Interactive CLI**: Beautiful terminal interface with model selection and folder picking
- **Direct Chat Mode**: Chat directly with the LLM without RAG context
- **Thinking Mode**: Toggle "thinking" output for supported models (like Qwen3)
- **Memory Optimized**: Streaming pipeline handles large documents with minimal RAM usage
- **SOTA Chunking**: Semantic chunking that respects document structure (headers, paragraphs)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        LocalRAG                             │
├─────────────────────────────────────────────────────────────┤
│  CLI Interface (cli.py)                                     │
│    ├── Model Selection (interactive)                        │
│    ├── Folder Selection (multi-select)                      │
│    ├── RAG Query Mode                                       │
│    └── Direct Chat Mode                                     │
├─────────────────────────────────────────────────────────────┤
│  Document Processor          │  RAG Engine                  │
│  (document_processor.py)     │  (rag_engine.py)             │
│    ├── MarkItDown conversion │    ├── Ollama embeddings     │
│    └── Semantic chunking     │    └── Ollama generation     │
├─────────────────────────────────────────────────────────────┤
│  Vector Store (vector_store.py)                             │
│    ├── Qdrant storage                                       │
│    └── Similarity search                                    │
└─────────────────────────────────────────────────────────────┘
          │                                    │
          ▼                                    ▼
   ┌─────────────┐                    ┌─────────────────┐
   │   Ollama    │                    │     Qdrant      │
   │  (Host OS)  │                    │    (Docker)     │
   │ :11434      │                    │ :6333 / :6334   │
   └─────────────┘                    └─────────────────┘
```

**Key Technologies:**
- **[Ollama](https://ollama.com/)**: Local LLM inference (runs on host system for GPU access)
- **[Qdrant](https://qdrant.tech/)**: High-performance vector database (runs in Docker)
- **[MarkItDown](https://github.com/microsoft/markitdown)**: Microsoft's document parsing library

## Prerequisites

- **Docker and Docker Compose**: For running Qdrant
- **Ollama**: Installed on your host system ([Install Ollama](https://ollama.com/download))
- **Python 3.10+**
- **RAM**: 8GB minimum, 16GB recommended

## Quick Start

### 1. Install Ollama (if not already installed)

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve
```

### 2. Clone and Setup

```bash
git clone <repository-url>
cd localrag

# Run setup (starts Qdrant in Docker)
./setup.sh

# Or use Make
make setup
```

### 3. Install the CLI

```bash
# Install in editable mode (recommended for development)
pip install -e .

# Or in a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e .
```

### 4. Pull Models (optional - auto-pulled on first use)

```bash
ollama pull nomic-embed-text   # Embedding model (768 dimensions)
ollama pull llama3.2           # Generation model
```

### 5. Run LocalRAG

```bash
cd /path/to/your/project
localrag
```

## Usage

### Main Menu

When you run `localrag`, you'll see these options:

```
What would you like to do?
> Chat with model              # Direct LLM chat (no RAG)
  Query indexed documents (RAG) # Ask questions about your docs
  Index new folders            # Add folders to the index
  Re-index (clear and rebuild) # Start fresh
  Show collection info         # View index statistics
  Exit
```

### Model Selection

On startup, you can interactively select models from your installed Ollama models:

```
Model Configuration

? Select embedding model
> nomic-embed-text:latest
  mxbai-embed-large:latest
  -- Enter custom model name --

? Select generation model
> llama3.2:latest
  qwen3:8b
  mistral:latest
  -- Enter custom model name --
```

### Indexing Documents

1. Select **Index new folders** from the menu
2. Choose folders to index (use Space to select, Enter to confirm)
3. Wait for processing (progress shown in real-time)

```
Processing folder: /path/to/docs
Embedding batch 1 (10 chunks, 3 files processed)...
Embedding batch 2 (10 chunks, 5 files processed)...
Storing in vector database (batches of 25)...

Indexing complete!
  Total chunks added: 156
  Total vectors: 156
```

### RAG Query Mode

Ask questions about your indexed documents:

```
================================================================================
RAG Query Mode
Thinking: OFF | Model: llama3.2:latest
Commands: 't' toggle think, /model, exit
================================================================================

Your question: What authentication methods are supported?

Answer:
Based on the documentation, the system supports JWT tokens and OAuth2...

Sources:
| File         | Score |
|--------------|-------|
| auth.md      | 0.847 |
| security.md  | 0.723 |
```

**Commands in Query Mode:**
- `t` or `/think` - Toggle thinking mode (shows model reasoning)
- `/model` - Switch to different models
- `exit` - Return to main menu

### Direct Chat Mode

Chat with the LLM without document context:

```
================================================================================
Direct Chat Mode
Thinking: OFF | Model: llama3.2:latest
Commands: 't' toggle think, /model, /clear, exit
================================================================================

You: Explain how transformers work
Assistant: Transformers are a neural network architecture...
```

**Commands in Chat Mode:**
- `t` or `/think` - Toggle thinking mode
- `/model` - Switch models
- `/clear` - Clear conversation history
- `exit` - Return to main menu

## Supported File Formats

| Format | Extensions |
|--------|------------|
| PDF | `.pdf` |
| Word | `.docx`, `.doc` |
| PowerPoint | `.pptx`, `.ppt` |
| Excel | `.xlsx`, `.xls` |
| Text | `.txt`, `.md` |
| HTML | `.html`, `.htm` |

## Makefile Commands

```bash
make help      # Show all available commands
make setup     # Run setup script (build + start)
make start     # Start Qdrant container
make stop      # Stop Qdrant container
make restart   # Restart services
make logs      # View container logs
make clean     # Stop and remove all data
make install   # Install Python package
make test      # Run tests
```

## Configuration

### Default Models

| Type | Model | Dimensions |
|------|-------|------------|
| Embedding | `nomic-embed-text` | 768 |
| Generation | `llama3.2` | - |

### Recommended Models for Low RAM (8GB)

- **Generation**: `llama3.2:1b`, `phi3:mini`, `qwen2:1.5b`
- **Embedding**: `nomic-embed-text` (default, efficient)

### Batch Size Tuning

Edit `cli.py` to adjust batch sizes based on available RAM:

| RAM | embedding_batch_size | upload_batch_size |
|-----|---------------------|-------------------|
| 4-8 GB | 5 | 10 |
| 8-16 GB | 10 (default) | 25 (default) |
| 16+ GB | 25 | 50 |

### Ports

| Service | Port | Protocol |
|---------|------|----------|
| Ollama | 11434 | HTTP |
| Qdrant HTTP | 6333 | HTTP |
| Qdrant gRPC | 6334 | gRPC |

## Project Structure

```
localrag/
├── src/localrag/
│   ├── __init__.py
│   ├── cli.py                 # Main CLI interface
│   ├── document_processor.py  # MarkItDown + chunking
│   ├── vector_store.py        # Qdrant integration
│   └── rag_engine.py          # Ollama RAG implementation
├── docker/
│   └── qdrant-config.yaml     # Qdrant settings
├── docker-compose.yml         # Docker Compose config
├── pyproject.toml             # Python package config
├── requirements.txt           # Dependencies
├── setup.sh                   # Setup script
├── Makefile                   # Make commands
└── README.md
```

## How It Works

### Document Processing Pipeline

```
Files → MarkItDown → Markdown → Semantic Chunking → Embeddings → Qdrant
```

1. **Discovery**: Scans directories for supported file types
2. **Conversion**: MarkItDown converts documents to Markdown
3. **Chunking**: SOTA semantic chunking respects headers and paragraphs
   - Default: 512 tokens (~2048 chars) with 15% overlap
   - Splits by markdown headers first, then paragraphs, then sentences
4. **Embedding**: Ollama generates vector embeddings
5. **Storage**: Vectors stored in Qdrant with metadata

### Query Pipeline

```
Question → Embedding → Similarity Search → Context Assembly → LLM → Answer
```

1. **Embedding**: Convert question to vector
2. **Search**: Find top-k similar chunks (default: 5)
3. **Context**: Assemble relevant chunks
4. **Generation**: LLM generates answer with citations
5. **Sources**: Display source files with relevance scores

## Troubleshooting

### Ollama Not Running

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama
ollama serve
```

### Qdrant Not Running

```bash
# Check container status
docker ps

# Start Qdrant
make start
# or
docker compose up -d

# View logs
make logs
```

### Models Not Found

```bash
# List installed models
ollama list

# Pull required models
ollama pull nomic-embed-text
ollama pull llama3.2
```

### Out of Memory

1. Use smaller models: `llama3.2:1b`, `phi3:mini`
2. Reduce batch sizes in `cli.py`
3. Close other applications
4. Process fewer files at once

### Port Already in Use

```bash
# Check what's using the port
lsof -i :11434  # Ollama
lsof -i :6333   # Qdrant

# Kill the process or use different ports
```

### Index Not Working

```bash
# Check Qdrant collections
curl http://localhost:6333/collections

# Clear and re-index
# Select "Re-index (clear and rebuild)" from menu
```

## Privacy and Security

- **100% Local**: No data leaves your machine
- **No API Keys**: No external services required
- **No Telemetry**: No tracking or analytics
- **Your Data**: Documents stay in local Qdrant
- **Open Source**: Full code transparency

## Development

### Setup Dev Environment

```bash
# Clone and install with dev dependencies
git clone <repository-url>
cd localrag
pip install -e ".[dev]"
```

### Running Tests

```bash
make test
# or
pytest
```

### Code Formatting

```bash
black src/ --line-length 100
ruff check src/ --line-length 100
```

### Syntax Check

```bash
python -m py_compile src/localrag/*.py
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [Ollama](https://ollama.com/) - Local LLM inference
- [Qdrant](https://qdrant.tech/) - Vector database
- [MarkItDown](https://github.com/microsoft/markitdown) - Document parsing by Microsoft
- [Rich](https://github.com/Textualize/rich) - Beautiful terminal output
- [Inquirer](https://github.com/magmax/python-inquirer) - Interactive prompts
