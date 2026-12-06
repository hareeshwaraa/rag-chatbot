<div align="center">

# 🤖 Local RAG Chatbot

**Chat privately with PDFs, Markdown, text, and CSV documents using LlamaIndex, persistent ChromaDB, Ollama/OpenAI, and a citation-aware Gradio UI.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.10-6D28D9?style=for-the-badge)](https://www.llamaindex.ai/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-F59E0B?style=for-the-badge)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111827?style=for-the-badge)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

<br />

![Local RAG Chatbot Demo](assets/demo.png)

</div>

---

## 📖 Table of Contents

- [✨ Overview](#-overview)
- [⭐️ Key Features](#️-key-features)
- [🧠 Architecture & Retrieval Flow](#-architecture--retrieval-flow)
- [🛠️ Tech Stack](#️-tech-stack)
- [📁 Project Structure](#-project-structure)
- [⚙️ Configuration](#️-configuration)
- [💻 Getting Started](#-getting-started)
  - [1. Local Setup (Recommended with `uv`)](#1-local-setup-recommended-with-uv)
  - [2. Docker & Docker Compose](#2-docker--docker-compose)
  - [3. Kaggle Notebook](#3-kaggle-notebook)
- [📊 Evaluation & Testing](#-evaluation--testing)
- [🧰 Development & Makefile Commands](#-development--makefile-commands)

---

## ✨ Overview

**Local RAG Chatbot** is an end-to-end Retrieval-Augmented Generation (RAG) application built to run locally or in containerized environments. Upload documents in `.pdf`, `.md`, `.txt`, or `.csv` formats, index them into a **persistent ChromaDB vector store**, and query them through a streaming **Gradio** web interface complete with **page-level source citations**, **relevance scores**, **live runtime tuning**, and **Markdown chat exports**.

It supports both fully offline execution via **Ollama** + **HuggingFace** models and cloud inference via **OpenAI** models, while automatically selecting between multi-query fusion and two-stage cross-encoder reranking based on query clarity.

---

## ⭐️ Key Features

- **📄 Format-Aware Multi-Document Ingestion**:
  - **PDF (`.pdf`)**: Page-by-page extraction via **PyMuPDF (`fitz`)** preserving `file_name` and `page_label` metadata for accurate page-level citations.
  - **Markdown & Text (`.md`, `.txt`)**: Clean UTF-8 text loading and normalization.
  - **Structured Tables (`.csv`)**: Row-wise `column: value` serialization via **Pandas** so tabular records retrieve cleanly.
  - Cross-platform path handling (`os.path.basename`) and per-file node caching.
- **💾 Persistent ChromaDB Vector Store**:
  - Stores and loads embeddings using **ChromaDB** (`chromadb.PersistentClient` locally in `data/chroma`, or `chromadb.HttpClient` against the `chromadb` service in Docker Compose with automatic fallback).
- **📌 Inline Source Citations & Relevance Scores**:
  - Automatically extracts `source_nodes` after streaming completes and appends deduplicated citations (`file_name`, PDF page number `p.N`, retrieval score, and text excerpt), toggleable via **Show Source Citations**.
- **🔀 Adaptive Hybrid Router Retrieval**:
  - Routes queries with `LLMSingleSelector` between:
    - **Query Fusion Retriever** (`QueryFusionRetriever` + `BM25Retriever` + `VectorIndexRetriever` with LLM query expansion) for ambiguous queries.
    - **Two-Stage Retriever** (`TwoStageRetriever` combining `BM25Retriever` + `VectorIndexRetriever` + `SentenceTransformerRerank`) for clear queries.
    - Falls back to standard `VectorIndexRetriever` when node count is within `top_k_rerank`.
- **🤖 Dynamic Model Discovery & Pulling (Local & Cloud)**:
  - Queries local **Ollama** (`/api/tags`) to auto-populate installed models with a one-click **Refresh (`↻`)** button, supports pulling new models with live progress, and supports **OpenAI** models (`gpt-3.5-turbo`, `gpt-4`, `gpt-4o`, `gpt-4-turbo`).
- **🎛️ Live Runtime Tuning & Chat Export**:
  - **Indexed Corpus Counter**: Displays active file and chunk counts in the sidebar.
  - **Setting Tab**: Edit the **System Prompt** and tune **LLM Temperature** (`0.0–1.0`) and **Top-K Reranked Chunks** (`1–15`) at runtime without restarting.
  - **Export MD**: Download the full conversation (including citations) as a formatted Markdown file.
  - **Output Tab**: Live-streaming execution and LlamaIndex logs (`logging.log`).
- **🌐 Bilingual Support**: English (`eng`) and Vietnamese (`vi`) prompt templates for QA, condensed chat history, query generation, and retriever selection.
- **📈 Evaluation & Unit Test Suite**: Synthetic QA generation (`QAGenerator`), retriever/generator benchmarking (`RAGPipelineEvaluator`), and `pytest` unit tests (`rag_chatbot/test/test.py`).

---

## 🧠 Architecture & Retrieval Flow

### End-to-End RAG Pipeline

![RAG Flow](./assets/rag-flow.svg)

### Hybrid Router & Two-Stage Retriever

![Retriever Architecture](./assets/retriever.svg)

```mermaid
flowchart LR
    A[PDF / MD / TXT / CSV Upload] --> B[Format-Aware Loader<br/>PyMuPDF · UTF-8 · Pandas]
    B --> C[SentenceSplitter Chunking]
    C --> D[HuggingFace Embeddings<br/>BAAI/bge-large-en-v1.5]
    D --> E[(ChromaDB Vector Store<br/>Local / HttpClient)]
    E --> F{Node Count > top_k_rerank?}
    F -- No --> G[VectorIndexRetriever]
    F -- Yes --> H[RouterRetriever<br/>LLMSingleSelector]
    H -- Ambiguous Query --> I[QueryFusionRetriever<br/>BM25 + Vector + Multi-Query Gen]
    H -- Clear Query --> J[TwoStageRetriever<br/>BM25 + Vector + BGE Reranker]
    G --> K[CondensePlusContextChatEngine]
    I --> K
    J --> K
    K --> L[Streaming Gradio Answer +<br/>Page-Level Citations & MD Export]
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Orchestration** | LlamaIndex (`llama-index`, `llama-index-retrievers-bm25`) |
| **Vector Store** | ChromaDB (`chromadb`, `llama-index-vector-stores-chroma`) |
| **Local LLM Runtime** | Ollama (`llama3:8b-instruct-q8_0` / `llama3.1:8b-instruct-q8_0` / custom models) |
| **Cloud LLM (Optional)** | OpenAI (`gpt-3.5-turbo`, `gpt-4`, `gpt-4o`, `gpt-4-turbo`) |
| **Embeddings** | HuggingFace (`BAAI/bge-large-en-v1.5`) or OpenAI (`text-embedding-ada-002`) |
| **Reranker** | Cross-Encoder (`BAAI/bge-reranker-large`) via `SentenceTransformerRerank` |
| **Document Parsing** | PyMuPDF (`fitz`) for PDFs, Pandas for CSVs, UTF-8 reader for TXT/MD |
| **Web UI** | Gradio (`gradio<5`) with custom light theme, live sliders, and Markdown export |
| **Package & Env Management** | `uv` + `pyproject.toml` + `uv.lock` |
| **Code Quality & CI** | Ruff, Deptry, Pytest, Makefile, GitHub Actions |

---

## 📁 Project Structure

```text
rag-chatbot/
├── .github/
│   ├── actions/build-python/action.yaml   # Composite uv + make check + pytest action
│   └── workflows/ci.yaml                  # GitHub Actions CI pipeline
├── assets/                                # UI avatars, demo screenshot & architecture SVGs
├── notebooks/
│   └── kaggle.ipynb                       # Ready-to-run Kaggle notebook with Ngrok
├── rag_chatbot/
│   ├── __init__.py
│   ├── __main__.py                        # CLI entry point (--host, --share)
│   ├── logger.py                          # Stdout-to-file logger for the UI Output tab
│   ├── ollama.py                          # Async Ollama server launcher & port checker
│   ├── pipeline.py                        # LocalRAGPipeline orchestrator & citation formatter
│   ├── core/
│   │   ├── embedding/embedding.py         # HuggingFace / OpenAI embedding loader
│   │   ├── engine/
│   │   │   ├── engine.py                  # SimpleChatEngine & CondensePlusContextChatEngine
│   │   │   └── retriever.py               # TwoStageRetriever, QueryFusion & RouterRetriever
│   │   ├── ingestion/ingestion.py         # Format-aware loader (.pdf/.md/.txt/.csv) & chunker
│   │   ├── model/model.py                 # Ollama & OpenAI LLM wrapper + model discovery/pull
│   │   ├── prompt/
│   │   │   ├── qa_prompt.py               # English & Vietnamese system/context prompts
│   │   │   ├── query_gen_prompt.py        # Multi-query generation templates
│   │   │   └── select_prompt.py           # Retriever tool selection prompt
│   │   └── vector_store/vector_store.py   # Persistent ChromaDB client & VectorStoreIndex
│   ├── eval/
│   │   ├── qa_generator.py                # Synthetic QA pair dataset generator
│   │   └── __main__.py                    # Retriever & generator evaluation CLI
│   ├── setting/setting.py                 # Pydantic settings (Ollama, Retriever, Ingestion, Storage)
│   ├── test/test.py                       # Pytest unit test suite
│   └── ui/
│       ├── theme.py                       # Custom Gradio light-mode JS & CSS styling
│       └── ui.py                          # Gradio Blocks UI, citations, tuning & MD export
├── scripts/
│   ├── install.sh                         # App install script
│   ├── install_extra.sh                   # Installs Ollama, Ngrok, uv & syncs dependencies
│   └── run.sh                             # Launch script with optional --ngrok tunneling
├── Dockerfile                             # CUDA-enabled PyTorch + uv container image
├── docker-compose.yml                     # Multi-service setup (app, chromadb, ollama)
├── Makefile                               # Format, lint, deptry, build & clean tasks
├── pyproject.toml                         # Dependencies & tool configuration
└── uv.lock                                # Locked dependency graph
```

---

## ⚙️ Configuration

All pipeline parameters are centrally defined in [`rag_chatbot/setting/setting.py`](rag_chatbot/setting/setting.py) using Pydantic models (`OllamaSettings`, `RetrieverSettings`, `IngestionSettings`, `StorageSettings`). Key defaults include:

| Group | Setting | Default | Description |
| :--- | :--- | :--- | :--- |
| **Ollama** | `llm` | `llama3:8b-instruct-q8_0` | Default Ollama model |
| **Ollama** | `port` / `context_window` | `11434` / `8000` | Server port & context window |
| **Ollama** | `temperature` / `chat_token_limit` | `0.1` / `4000` | Default temperature (tunable in UI) & memory limit |
| **Retriever** | `num_queries` / `similarity_top_k` | `5` / `20` | Multi-query count & top-k candidates |
| **Retriever** | `retriever_weights` | `[0.4, 0.6]` | BM25 vs. Vector fusion weights |
| **Retriever** | `top_k_rerank` / `rerank_llm` | `6` / `BAAI/bge-reranker-large` | Reranked chunks kept (tunable in UI) & reranker |
| **Ingestion** | `embed_llm` | `BAAI/bge-large-en-v1.5` | HuggingFace embedding model |
| **Ingestion** | `chunk_size` / `chunk_overlap` | `512` / `32` | `SentenceSplitter` chunk size & overlap |
| **Storage** | `persist_dir_chroma` / `collection_name` | `data/chroma` / `collection` | Local ChromaDB persistence path & collection |

---

## 💻 Getting Started

### Prerequisites

- **Python**: `>= 3.11`
- **`uv`**: Fast Python package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Ollama** (for local LLMs) — [Download Ollama](https://ollama.com/)
- *(Optional)* **OpenAI API Key** in a `.env` file (`OPENAI_API_KEY=...`) if using GPT models
- *(Optional)* **Docker & Docker Compose** for containerized deployment

---

### 1. Local Setup (Recommended with `uv`)

```bash
git clone https://github.com/hareeshwaraa/rag-chatbot.git
cd rag-chatbot
uv sync --locked
uv run python -m rag_chatbot --host localhost
```

Or on Linux, use the setup & launch scripts:

```bash
bash ./scripts/install_extra.sh
bash ./scripts/run.sh            # or: bash ./scripts/run.sh --ngrok
```

Open **`http://localhost:7860/`** (or the Ngrok URL if enabled).

---

### 2. Docker & Docker Compose

Spin up the **app**, **ChromaDB** (`:8000`), and **Ollama** (`:11434`) containers together:

```bash
docker compose up --build
```

Then open **`http://localhost:7860/`** in your browser.

---

### 3. Kaggle Notebook

1. Import [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb) into Kaggle (enable GPU accelerator).
2. Replace `<YOUR_NGROK_TOKEN>` with your Ngrok auth token.
3. Run all cells and open the generated Ngrok URL.

---

## 📊 Evaluation & Testing

### Run Unit Tests

```bash
uv run pytest rag_chatbot/test/test.py
```

### Run RAG Pipeline Benchmarks

```bash
# Evaluate retriever strategies (base, bm25, base_rerank, bm25_rerank, router)
uv run python -m rag_chatbot.eval \
  --type retriever \
  --llm llama3:8b-instruct-q8_0 \
  --host localhost \
  --dataset val_dataset/dataset.json \
  --docstore val_dataset/docstore.json

# Evaluate generator outputs with a teacher judge model
uv run python -m rag_chatbot.eval \
  --type generator \
  --llm llama3:8b-instruct-q8_0 \
  --teacher gpt-4o \
  --host localhost \
  --dataset val_dataset/dataset.json \
  --docstore val_dataset/docstore.json
```

---

## 🧰 Development & Makefile Commands

```bash
make install   # Sync runtime + dev dependencies into .venv
make format    # Format code with ruff
make lint      # Lint code with ruff
make fix       # Auto-fix lint issues
make deptry    # Check for unused or missing dependencies
make check     # Run format + lint + deptry
make build     # Build sdist and wheel into dist/
make clean     # Remove caches and build artifacts
```
