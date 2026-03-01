# 📄 RAG Document Q&A System

A full-stack **Retrieval-Augmented Generation (RAG)** application that lets users upload documents, build a searchable vector index, and ask natural-language questions — with answers grounded in the uploaded content. The system retrieves the most relevant document chunks and feeds them to a language model to produce accurate, source-cited responses.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
   - [High-Level Data Flow](#high-level-data-flow)
   - [System Architecture Diagram](#system-architecture-diagram)
3. [Project Structure](#project-structure)
4. [Core Modules (Backend)](#core-modules-backend)
   - [app.py — FastAPI Server](#apppy--fastapi-server)
   - [ingest.py — CLI Ingestion Script](#ingestpy--cli-ingestion-script)
   - [src/loader.py — Document Loader](#srcloaderpy--document-loader)
   - [src/splitter.py — Text Splitter](#srcsplitterpy--text-splitter)
   - [src/embeddings.py — Embedding Model](#srcembeddingspy--embedding-model)
   - [src/vectordb.py — FAISS Vector Database](#srcvectordbpy--faiss-vector-database)
   - [src/rag_pipeline.py — RAG Pipeline](#srcrag_pipelinepy--rag-pipeline)
   - [src/utils.py — Configuration & Utilities](#srcutilspy--configuration--utilities)
5. [Frontend](#frontend)
   - [App.js — Main Application Shell](#appjs--main-application-shell)
   - [FileUpload.js — Drag-and-Drop Upload](#fileuploadjs--drag-and-drop-upload)
   - [DocumentList.js — Document Manager](#documentlistjs--document-manager)
   - [ChatInterface.js — Q&A Chat](#chatinterfacejs--qa-chat)
6. [API Endpoints](#api-endpoints)
7. [Configuration (.env)](#configuration-env)
8. [LLM Provider Options](#llm-provider-options)
9. [Tech Stack & Key Libraries](#tech-stack--key-libraries)
10. [Getting Started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Local Development](#local-development)
    - [Docker Deployment](#docker-deployment)
11. [Docker Architecture](#docker-architecture)
12. [How a Question Gets Answered (Step by Step)](#how-a-question-gets-answered-step-by-step)
13. [Environment Variables Reference](#environment-variables-reference)

---

## Overview

The RAG Document Q&A System solves the problem of **asking questions about your own documents** (PDFs, TXT files, Markdown). Unlike a generic chatbot, every answer is grounded in the content you upload — the system retrieves relevant passages first, then generates a response using those passages as context.

### Key Features

| Feature | Description |
|---|---|
| **Multi-format document upload** | Supports PDF, TXT, and Markdown files via drag-and-drop |
| **Intelligent chunking** | Splits documents into overlapping chunks using recursive character splitting |
| **Semantic search** | Embeds chunks using a HuggingFace sentence-transformer and indexes them in FAISS |
| **Dual LLM support** | Switch between a local HuggingFace model (`flan-t5-base`) and Google Gemini |
| **Source citations** | Every answer includes collapsible source references showing which document passages were used |
| **REST API** | Clean FastAPI backend with upload, ingest, ask, list, and delete endpoints |
| **React frontend** | Modern, responsive UI with real-time chat interface |
| **Docker-ready** | Full `docker-compose` setup with nginx reverse proxy |

---

## Architecture

### High-Level Data Flow

The system operates in two phases:

#### Phase 1: Document Ingestion

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐     ┌───────────────┐     ┌────────────┐
│  Upload   │────▶│  Document    │────▶│    Text      │────▶│   Embedding   │────▶│   FAISS    │
│  (files)  │     │  Loader      │     │  Splitter    │     │    Model      │     │   Index    │
└──────────┘     │ (PyPDF/Text) │     │(Recursive)   │     │(Instructor/   │     │  (disk)    │
                 └──────────────┘     └──────────────┘     │ MiniLM)       │     └────────────┘
                                                           └───────────────┘
```

1. **Upload** — Files are saved to `data/raw/`
2. **Load** — `DocumentLoader` reads PDFs (via PyPDF) and text/markdown files into LangChain `Document` objects
3. **Split** — `TextSplitter` breaks documents into small, overlapping chunks (default: 300 chars, 30 overlap)
4. **Embed** — `EmbeddingModel` converts each chunk into a dense vector using a sentence-transformer
5. **Index** — `VectorDatabase` builds a FAISS similarity-search index and saves it to disk

#### Phase 2: Question Answering

```
┌──────────┐     ┌───────────────┐     ┌────────────┐     ┌─────────────┐     ┌──────────┐
│ Question  │────▶│   Embedding   │────▶│   FAISS    │────▶│  LLM (local │────▶│  Answer   │
│  (user)   │     │    Model      │     │  Retriever │     │  or Gemini) │     │ + Sources │
└──────────┘     └───────────────┘     └────────────┘     └─────────────┘     └──────────┘
```

1. **Embed query** — The user's question is embedded using the same model
2. **Retrieve** — FAISS finds the top-K most similar chunks (default: K=2)
3. **Generate** — The retrieved chunks are injected into a prompt template and sent to the LLM
4. **Respond** — The LLM's answer + source documents are returned to the frontend

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React)                         │
│  ┌─────────────┐  ┌───────────────┐  ┌───────────────────────┐  │
│  │ FileUpload   │  │ DocumentList  │  │   ChatInterface       │  │
│  │ (drag/drop)  │  │ (list/delete) │  │ (question → answer)   │  │
│  └──────┬───────┘  └──────┬────────┘  └──────────┬────────────┘  │
│         │                 │                      │               │
│         └────────────┬────┴──────────────────────┘               │
│                      │  HTTP (axios)                             │
│                :3000 │                                           │
├──────────────────────┼───────────────────────────────────────────┤
│                      │  nginx reverse proxy (Docker)            │
├──────────────────────┼───────────────────────────────────────────┤
│                      ▼                                          │
│              FastAPI Backend (:8000)                             │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  /upload  →  Save files to data/raw/                    │    │
│  │  /ingest  →  Load → Split → Embed → FAISS              │    │
│  │  /ask     →  Embed query → Retrieve → LLM → Answer     │    │
│  │  /documents → List / Delete uploaded files              │    │
│  └───────────────────────┬─────────────────────────────────┘    │
│                          │                                      │
│     ┌────────────────────┼────────────────────┐                 │
│     ▼                    ▼                    ▼                 │
│  ┌────────┐     ┌──────────────┐     ┌──────────────┐          │
│  │ FAISS  │     │  Embedding   │     │     LLM      │          │
│  │ Index  │     │   Model      │     │ (HF / Gemini)│          │
│  │ (disk) │     │ (HuggingFace)│     └──────────────┘          │
│  └────────┘     └──────────────┘                               │
│                                                                 │
│     data/raw/          vector_store/faiss_index/                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
rag-doc-qa/
├── app.py                      # FastAPI backend entry point
├── ingest.py                   # CLI ingestion script
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Backend Docker image
├── docker-compose.yml          # Multi-container orchestration
├── .env                        # Runtime configuration
│
├── src/                        # Core backend modules
│   ├── __init__.py
│   ├── loader.py               # Document loading (PDF, TXT, MD)
│   ├── splitter.py             # Text chunking
│   ├── embeddings.py           # Embedding model wrapper
│   ├── vectordb.py             # FAISS vector store management
│   ├── rag_pipeline.py         # RAG orchestration + LLM
│   └── utils.py                # Config, logging, helpers
│
├── frontend/                   # React frontend
│   ├── Dockerfile              # Frontend Docker image (multi-stage)
│   ├── nginx.conf              # Nginx config with API proxy
│   ├── package.json            # Node.js dependencies
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── App.js              # Main app shell
│       ├── App.css             # Global styles (dark theme)
│       ├── index.js            # React entry point
│       └── components/
│           ├── FileUpload.js   # Drag-and-drop upload zone
│           ├── DocumentList.js # Document list with delete
│           └── ChatInterface.js# Chat UI with source viewer
│
├── data/
│   ├── raw/                    # Uploaded documents land here
│   └── processed/              # (reserved for future processing)
│
└── vector_store/
    └── faiss_index/
        └── index.faiss         # Persisted FAISS index
```

---

## Core Modules (Backend)

### `app.py` — FastAPI Server

The main application entry point that exposes the REST API.

**Responsibilities:**
- Defines all HTTP endpoints (upload, ingest, ask, documents, health)
- Manages singleton lifecycle of `EmbeddingModel`, `VectorDatabase`, and `RAGPipeline`
- Configures CORS middleware for cross-origin frontend requests
- Uses lazy initialization — the heavy LLM is only loaded on the first `/ask` request, not during ingestion

**Key Design Decisions:**
- **Lazy LLM loading**: The `/ingest` endpoint only loads the embedding model, keeping ingestion fast. The LLM model is initialized on the first `/ask` call via `_get_rag()`.
- **Singleton pattern**: `_embedding_model`, `_vector_db`, and `_rag` are module-level globals reused across requests so models are never loaded twice.

```python
# Lazy initialization — LLM only loads when first question is asked
def _get_rag() -> RAGPipeline:
    global _embedding_model, _vector_db, _rag
    if _rag is None:
        _embedding_model = _embedding_model or EmbeddingModel()
        _vector_db = _vector_db or VectorDatabase(embedding_model=_embedding_model)
        _rag = RAGPipeline(embedding_model=_embedding_model, vector_db=_vector_db)
    return _rag
```

---

### `ingest.py` — CLI Ingestion Script

A standalone script for batch ingestion outside the web server.

**Usage:**
```bash
python ingest.py
```

**Pipeline:**
1. Loads all documents from `data/raw/`
2. Splits them into chunks
3. Embeds and indexes them in FAISS
4. Saves the index to `vector_store/faiss_index/`

Useful for initial data loading or re-indexing without starting the full server.

---

### `src/loader.py` — Document Loader

Reads files from disk and converts them into LangChain `Document` objects.

| File Type | Loader Used | Library |
|---|---|---|
| `.pdf` | `PyPDFLoader` | pypdf |
| `.txt` | `TextLoader` | langchain-community |
| `.md` | `TextLoader` | langchain-community |

**Key Methods:**
- `load_single_document(file_path)` — Loads one file, enriches metadata with `source` and `filename`
- `load_directory(directory)` — Recursively walks a directory, loading all supported files

**Metadata enrichment:**
Each document gets `source` (full path) and `filename` (base name) metadata, which later appears in source citations.

---

### `src/splitter.py` — Text Splitter

Breaks documents into smaller, overlapping chunks suitable for embedding.

**Algorithm:** Uses LangChain's `RecursiveCharacterTextSplitter` which tries to split on natural boundaries in this priority order:
1. `\n\n` (paragraph breaks)
2. `\n` (line breaks)
3. `. ` (sentence endings)
4. ` ` (word boundaries)
5. `""` (character level — last resort)

**Configuration:**
| Parameter | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 300 | Maximum characters per chunk |
| `CHUNK_OVERLAP` | 30 | Characters of overlap between adjacent chunks |

Overlap ensures that information spanning a chunk boundary is captured in at least one chunk.

---

### `src/embeddings.py` — Embedding Model

Wraps a HuggingFace sentence-transformer into a LangChain-compatible embedding object.

**Default Model:** `hkunlp/instructor-large` — an instruction-aware embedding model that accepts task-specific instructions for better retrieval quality.

**Fallback:** `all-MiniLM-L6-v2` (~80 MB, very fast on CPU) — configured as the code-level default.

**How it works:**
- Text chunks → Dense vectors (768-dimensional for instructor-large)
- The same model embeds both documents (at ingestion) and queries (at question time)
- Cosine similarity between vectors determines relevance

---

### `src/vectordb.py` — FAISS Vector Database

Manages the **Facebook AI Similarity Search (FAISS)** index for fast nearest-neighbor retrieval.

**Key Methods:**

| Method | Description |
|---|---|
| `create_from_documents(docs)` | Builds a new FAISS index from document chunks |
| `add_documents(docs)` | Appends documents to an existing index |
| `save(directory)` | Persists the index to disk (`index.faiss`) |
| `load(directory)` | Loads a previously saved index |
| `as_retriever(top_k)` | Returns a LangChain `Retriever` for use in chains |
| `similarity_search(query, top_k)` | Direct similarity search returning top-K documents |
| `index_exists(directory)` | Checks if a saved index exists on disk |

**Storage:** The index is saved to `vector_store/faiss_index/index.faiss`. FAISS uses an in-memory flat index with exact L2 distance search — fast for datasets up to ~1M vectors on CPU.

---

### `src/rag_pipeline.py` — RAG Pipeline

The **central orchestrator** that ties retrieval and generation together using LangChain's `RetrievalQA` chain.

**Components:**

```
RAGPipeline
├── EmbeddingModel      → Converts text to vectors
├── VectorDatabase      → Stores/retrieves vectors (FAISS)
├── LLM                 → Generates answers
│   ├── HuggingFace     → Local (flan-t5-base, Seq2Seq)
│   └── Google Gemini   → Cloud (gemini-2.0-flash)
├── PromptTemplate      → Structures the context + question
└── RetrievalQA Chain   → LangChain chain (stuff strategy)
```

**Prompt Template:**
```
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know — do not
try to make up an answer. Keep your answer concise and informative.

Context:
{context}

Question: {question}

Answer:
```

**Chain Strategy:** Uses the `"stuff"` strategy — all retrieved chunks are concatenated ("stuffed") into a single prompt. This is the simplest and most effective approach for small-to-medium context windows.

**LLM Selection:**
- **`LLM_PROVIDER=huggingface`** — Loads `google/flan-t5-base` locally using HuggingFace Transformers. Input is automatically truncated to 512 tokens.
- **`LLM_PROVIDER=google`** — Uses `gemini-2.0-flash` via the Google Generative AI API. Requires a valid `GOOGLE_API_KEY`.

---

### `src/utils.py` — Configuration & Utilities

Centralized configuration loader that reads all tuneable values from environment variables (via `.env`).

**Responsibilities:**
- Loads `.env` file using `python-dotenv`
- Sets up structured logging
- Defines all project paths (`DATA_RAW_DIR`, `VECTOR_STORE_DIR`, etc.)
- Exposes typed configuration constants used across all modules
- Provides helper functions: `get_file_extension()`, `ensure_directories()`

All configuration is externalized — the system can be fully reconfigured without touching code.

---

## Frontend

A single-page React application with a dark-themed UI, communicating with the backend via Axios HTTP calls.

### `App.js` — Main Application Shell

The root component that orchestrates the entire UI. It manages:
- **State:** document list, ingestion status, status messages
- **Layout:** Two-panel grid — documents panel (left) and chat panel (right)
- **Handlers:** Upload, delete, ingest, and ask operations
- **API base URL:** Configurable via `REACT_APP_API_URL` (defaults to `http://localhost:8000`)

### `FileUpload.js` — Drag-and-Drop Upload

Uses the `react-dropzone` library to provide a drag-and-drop zone. Accepts `.pdf`, `.txt`, and `.md` files. Multiple files can be uploaded simultaneously. Files are sent as `multipart/form-data` to the `/upload` endpoint.

### `DocumentList.js` — Document Manager

Renders the list of uploaded documents with:
- Filename display
- Human-readable file sizes (B / KB / MB)
- Per-document delete button (calls `DELETE /documents/{filename}`)

### `ChatInterface.js` — Q&A Chat

A full chat interface with:
- **Message history** — Scrollable, auto-scrolling message feed
- **User/bot message bubbles** — Visually distinct styling
- **Markdown rendering** — Bot responses are rendered as Markdown via `react-markdown`
- **Source citations** — Each answer has a collapsible "Show sources" toggle showing the document filename, page number, and a 200-character content preview
- **Loading state** — Shows a "Thinking…" indicator while waiting for the backend
- **Keyboard support** — Enter to send, Shift+Enter for newline

---

## API Endpoints

| Method | Endpoint | Description | Request Body | Response |
|---|---|---|---|---|
| `GET` | `/health` | Liveness check | — | `{"status": "healthy"}` |
| `POST` | `/upload` | Upload document files | `multipart/form-data` (files) | `{"message": "...", "files": [...]}` |
| `POST` | `/ingest` | Process docs → chunks → FAISS index | — | `{"message": "...", "documents_loaded": N, "chunks_created": N}` |
| `POST` | `/ask` | Ask a question | `{"question": "..."}` | `{"question": "...", "answer": "...", "sources": [...]}` |
| `GET` | `/documents` | List uploaded documents | — | `[{"filename": "...", "size_bytes": N}, ...]` |
| `DELETE` | `/documents/{filename}` | Delete a document | — | `{"message": "Deleted ..."}` |

---

## Configuration (.env)

```env
# ── LLM Provider ────────────────────────────────
LLM_PROVIDER=huggingface          # "huggingface" (local) or "google" (Gemini)
GOOGLE_API_KEY=your-key-here      # Required only for google provider

# ── Model Configuration ─────────────────────────
EMBEDDING_MODEL_NAME=hkunlp/instructor-large
LLM_MODEL_NAME=google/flan-t5-base
LLM_MAX_LENGTH=512
LLM_TEMPERATURE=0.3

# ── Chunking ────────────────────────────────────
CHUNK_SIZE=300                    # Max characters per chunk
CHUNK_OVERLAP=30                  # Overlap between chunks

# ── Retrieval ───────────────────────────────────
RETRIEVAL_TOP_K=2                 # Number of chunks to retrieve
```

---

## LLM Provider Options

| Provider | Model | Type | Pros | Cons |
|---|---|---|---|---|
| `huggingface` | `google/flan-t5-base` | Local (CPU) | Free, no API key, fully offline | Smaller model, shorter answers |
| `google` | `gemini-2.0-flash` | Cloud API | Much more capable, longer answers | Requires API key, has rate limits/quotas |

Switch providers by changing `LLM_PROVIDER` in `.env` and restarting the backend.

---

## Tech Stack & Key Libraries

### Backend (Python)

| Library | Purpose |
|---|---|
| **FastAPI** | Async REST API framework |
| **Uvicorn** | ASGI server |
| **LangChain** (`langchain-classic`, `langchain-core`, `langchain-community`) | RAG chain orchestration |
| **LangChain HuggingFace** (`langchain-huggingface`) | HuggingFace model integration |
| **Transformers** | Local LLM loading (flan-t5-base) |
| **Sentence-Transformers** | Embedding model support |
| **InstructorEmbedding** | Instruction-aware embeddings |
| **FAISS** (`faiss-cpu`) | Dense vector similarity search |
| **PyPDF** | PDF document parsing |
| **python-dotenv** | Environment variable management |
| **Pydantic** | Request/response validation |

### Frontend (JavaScript)

| Library | Purpose |
|---|---|
| **React 18** | UI framework |
| **Axios** | HTTP client for API calls |
| **react-dropzone** | Drag-and-drop file upload |
| **react-markdown** | Markdown rendering in chat |
| **react-scripts** | Build toolchain (Create React App) |

### Infrastructure

| Tool | Purpose |
|---|---|
| **Docker** | Containerization |
| **Docker Compose** | Multi-container orchestration |
| **Nginx** | Reverse proxy + static file serving |

---

## Getting Started

### Prerequisites

- **Python 3.11+**
- **Node.js 18+** (for frontend)
- **Git**

### Local Development

#### 1. Clone and set up the backend

```bash
git clone <repo-url>
cd rag-doc-qa

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\Activate.ps1
# Activate (Linux/macOS)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### 2. Configure environment

```bash
# Copy and edit .env
cp .env.example .env
# Edit .env to set LLM_PROVIDER, GOOGLE_API_KEY (if using Gemini), etc.
```

#### 3. Start the backend

```bash
python app.py
# Server runs at http://localhost:8000
```

#### 4. Set up and start the frontend

```bash
cd frontend
npm install
npm start
# Frontend runs at http://localhost:3000
```

#### 5. Use the application

1. Open `http://localhost:3000` in your browser
2. **Drag and drop** PDF, TXT, or MD files into the upload zone
3. Click **"⚙ Ingest Documents"** to build the vector index
4. **Ask questions** in the chat interface

#### Alternative: CLI Ingestion

```bash
# Place files in data/raw/ manually, then:
python ingest.py
# Start the server:
python app.py
```

### Docker Deployment

```bash
# Build and start both containers
docker-compose up --build -d

# Frontend: http://localhost:3000
# Backend:  http://localhost:8000
```

---

## Docker Architecture

The Docker setup uses two containers orchestrated by `docker-compose`:

```
┌──────────────────────────────────────────────────────┐
│                  docker-compose                       │
│                                                      │
│  ┌──────────────────────┐  ┌──────────────────────┐  │
│  │   rag-frontend       │  │   rag-backend        │  │
│  │   (nginx:alpine)     │  │   (python:3.11-slim) │  │
│  │                      │  │                      │  │
│  │  :3000 → :80         │  │  :8000               │  │
│  │  ┌────────────────┐  │  │  ┌────────────────┐  │  │
│  │  │ React SPA      │  │  │  │ FastAPI +      │  │  │
│  │  │ (static build) │  │  │  │ Uvicorn        │  │  │
│  │  └────────────────┘  │  │  └────────────────┘  │  │
│  │  ┌────────────────┐  │  │                      │  │
│  │  │ nginx proxy    │──┼──│──▶ /upload /ingest   │  │
│  │  │ /api → backend │  │  │    /ask /documents   │  │
│  │  └────────────────┘  │  │                      │  │
│  └──────────────────────┘  └──────────────────────┘  │
│                                                      │
│  Volumes:                                            │
│    ./data ─────────────── /app/data                  │
│    ./vector_store ──────── /app/vector_store          │
└──────────────────────────────────────────────────────┘
```

**Frontend container:**
- Multi-stage build: Node.js builds the React app, then Nginx serves the static files
- Nginx proxies all API routes (`/upload`, `/ingest`, `/ask`, `/documents`, `/health`) to the backend container
- `proxy_read_timeout` is set to 600s for ingestion and 120s for ask to handle long-running ML operations

**Backend container:**
- Based on `python:3.11-slim` with build-essential for compiling ML dependencies
- Data and vector store directories are mounted as Docker volumes for persistence
- Environment variables can be overridden in `docker-compose.yml`

---

## How a Question Gets Answered (Step by Step)

Here is the complete journey of a user question through the system:

```
User types: "What is the main conclusion of the report?"
```

1. **Frontend** — `ChatInterface.js` captures the question, adds it to the message history, and sends `POST /ask {"question": "..."}` via Axios

2. **FastAPI** — `app.py` receives the request at the `/ask` endpoint, calls `_get_rag()` to get (or lazily create) the RAGPipeline

3. **Pipeline init** (first call only):
   - `EmbeddingModel` loads `hkunlp/instructor-large` into memory
   - `VectorDatabase` loads the FAISS index from disk
   - `RAGPipeline._build_llm()` loads the LLM (flan-t5-base locally, or connects to Gemini)
   - `RetrievalQA` chain is constructed

4. **Embed the query** — The question is converted into a dense vector using the same embedding model used during ingestion

5. **FAISS retrieval** — The vector is compared against all indexed chunk vectors using L2 distance; the top-K (default: 2) most similar chunks are returned

6. **Prompt construction** — The retrieved chunks are inserted into the prompt template:
   ```
   Context:
   [chunk 1 text]
   [chunk 2 text]

   Question: What is the main conclusion of the report?

   Answer:
   ```

7. **LLM generation** — The stuffed prompt is sent to the LLM, which generates a concise answer grounded in the provided context

8. **Response assembly** — The answer string + source document metadata (filename, page number, content preview) are packaged into a JSON response

9. **Frontend rendering** — `ChatInterface.js` receives the response, renders the answer as Markdown, and provides a collapsible source viewer

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `huggingface` | LLM backend: `huggingface` (local) or `google` (Gemini) |
| `GOOGLE_API_KEY` | — | Google AI API key (required for `google` provider) |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | HuggingFace embedding model name |
| `LLM_MODEL_NAME` | `google/flan-t5-base` | HuggingFace LLM model name |
| `LLM_MAX_LENGTH` | `512` | Maximum output token length |
| `LLM_TEMPERATURE` | `0.3` | Generation temperature (0 = deterministic, 1 = creative) |
| `CHUNK_SIZE` | `1000` | Maximum characters per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between adjacent chunks |
| `RETRIEVAL_TOP_K` | `4` | Number of chunks retrieved per query |
| `DATA_RAW_DIR` | `data/raw` | Directory for uploaded documents |
| `DATA_PROCESSED_DIR` | `data/processed` | Directory for processed data |
| `VECTOR_STORE_DIR` | `vector_store/faiss_index` | Directory for the FAISS index |
| `REACT_APP_API_URL` | `http://localhost:8000` | Backend API URL (frontend) |

---

## License

This project is provided as-is for educational and research purposes.
