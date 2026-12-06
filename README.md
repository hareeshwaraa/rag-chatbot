<div align="center">

# 🤖 Local RAG Chatbot

**Chat privately with multiple PDFs and documents locally using LlamaIndex, Ollama, HuggingFace, and Gradio.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.10-6D28D9?style=for-the-badge)](https://www.llamaindex.ai/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-111827?style=for-the-badge)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-10B981?style=for-the-badge)](LICENSE)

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
- [📊 Evaluation Suite](#-evaluation-suite)
- [🧰 Development & Makefile Commands](#-development--makefile-commands)
- [🌿 Branching Strategy](#-branching-strategy)
- [📄 License](#-license)

---

## ✨ Overview

**Local RAG Chatbot** is an end-to-end Retrieval-Augmented Generation (RAG) application built to run locally or in containerized environments. Upload one or multiple documents, automatically chunk and embed them into a searchable vector and keyword index, and query them through a clean, streaming **Gradio** web interface.

It supports both fully offline execution via **Ollama** + **HuggingFace** models and cloud inference via **OpenAI** models, while automatically selecting between multi-query fusion and two-stage reranking based on query clarity.

---

## ⭐️ Key Features

- **📄 Multi-Document Ingestion**: Upload multiple `.pdf`, `.txt`, and `.csv` files directly from the UI. PDFs are extracted via **PyMuPDF (`fitz`)**, cleaned/normalized, split into chunks with `SentenceSplitter`, and cached in memory per filename to avoid duplicate processing.
- **🔀 Adaptive Hybrid Router Retrieval**: Automatically routes queries with `LLMSingleSelector` between:
  - **Query Fusion Retriever** (`QueryFusionRetriever` + `BM25Retriever` + `VectorIndexRetriever` with LLM query expansion) for ambiguous or underspecified queries.
  - **Two-Stage Retriever** (`TwoStageRetriever` combining `BM25Retriever` + `VectorIndexRetriever` + `SentenceTransformerRerank`) for clear, direct queries.
  - Falls back to standard `VectorIndexRetriever` when the ingested corpus contains fewer nodes than `top_k_rerank`.
- **🤖 Flexible LLM Support (Local & Cloud)**:
  - **Ollama**: Auto-starts `ollama serve` locally on port `11434` if not running, checks installed models, and lets you pull models with live download progress right from the Gradio UI.
  - **OpenAI**: Seamless switching to `gpt-3.5-turbo`, `gpt-4`, `gpt-4o`, or `gpt-4-turbo`.
- **💬 Dual Interaction Modes**:
  - **QA Mode**: Single-turn document-grounded question answering without prior chat memory bias.
  - **Chat Mode**: Context-aware multi-turn conversations powered by `CondensePlusContextChatEngine` and `ChatMemoryBuffer`.
- **🌐 Bilingual Support**: Built-in English (`eng`) and Vietnamese (`vi`) system prompts, context templates, query-condensing prompts, and query-generation prompts.
- **🖥️ Rich Gradio Interface**:
  - **Interface Tab**: Collapsible settings sidebar, live status indicator, model selector/puller, document upload & reset controls, streaming responses, and `Undo` / `Clear` / `Reset` actions.
  - **Setting Tab**: Live-editable System Prompt for custom assistant behavior.
  - **Output Tab**: Real-time application and LlamaIndex trace logs (`logging.log`).
- **📈 Built-in RAG Evaluation**: Includes a synthetic QA dataset generator (`QAGenerator`) and async evaluation pipeline (`RAGPipelineEvaluator`) measuring retriever (`Hit Rate`, `MRR`) and generator (`Faithfulness`, `Answer Relevancy`, `Context Relevancy`) quality.
- **🐳 Ready for Local, Docker, Ngrok & Kaggle**: Run locally with `uv`, deploy multi-container stacks (`app`, `chromadb`, `ollama`) with Docker Compose, expose via Ngrok (`--ngrok`), or launch on Kaggle GPUs.

---

## 🧠 Architecture & Retrieval Flow

### End-to-End RAG Pipeline

![RAG Flow](./assets/rag-flow.svg)

### Hybrid Router & Two-Stage Retriever

![Retriever Architecture](./assets/retriever.svg)

```mermaid
flowchart LR
    A[PDF / TXT / CSV Upload] --> B[PyMuPDF + Text Normalization]
    B --> C[SentenceSplitter Chunking]
    C --> D[HuggingFace Embeddings<br/>BAAI/bge-large-en-v1.5]
    D --> E{Node Count > top_k_rerank?}
    E -- No --> F[VectorIndexRetriever]
    E -- Yes --> G[RouterRetriever<br/>LLMSingleSelector]
    G -- Ambiguous Query --> H[QueryFusionRetriever<br/>BM25 + Vector + Multi-Query Gen]
    G -- Clear Query --> I[TwoStageRetriever<br/>BM25 + Vector + BGE Reranker]
    F --> J[CondensePlusContextChatEngine]
    H --> J
    I --> J
    J --> K[Streaming Gradio Response]
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Orchestration** | LlamaIndex (`llama-index`, `llama-index-retrievers-bm25`) |
| **Local LLM Runtime** | Ollama (`llama3:8b-instruct-q8_0` / `llama3.1:8b-instruct-q8_0` / custom models) |
| **Cloud LLM (Optional)** | OpenAI (`gpt-3.5-turbo`, `gpt-4`, `gpt-4o`, `gpt-4-turbo`) |
| **Embeddings** | HuggingFace (`BAAI/bge-large-en-v1.5`) or OpenAI (`text-embedding-ada-002`) |
| **Reranker** | Cross-Encoder (`BAAI/bge-reranker-large`) via `SentenceTransformerRerank` |
| **PDF Processing** | PyMuPDF (`fitz`) |
| **Vector Storage** | LlamaIndex `VectorStoreIndex` / ChromaDB service in Docker Compose |
| **Web UI** | Gradio (`gradio<5`) with custom theme & CSS |
| **Package & Env Management** | `uv` + `pyproject.toml` + `uv.lock` |
| **Code Quality & CI** | Ruff, Deptry, Pytest, Makefile, GitHub Actions |

---

## 📁 Project Structure

```text
rag-chatbot/
├── .github/
│   ├── actions/build-python/action.yaml   # Composite uv + make check action
│   └── workflows/ci.yaml                  # GitHub Actions CI pipeline
├── assets/                                # UI avatars, demo screenshot & architecture SVGs
├── notebooks/
│   └── kaggle.ipynb                       # Ready-to-run Kaggle notebook with Ngrok
├── rag_chatbot/
│   ├── __init__.py
│   ├── __main__.py                        # CLI entry point (--host, --share)
│   ├── logger.py                          # Stdout-to-file logger for the UI Output tab
│   ├── ollama.py                          # Async Ollama server launcher & port checker
│   ├── pipeline.py                        # Core LocalRAGPipeline orchestrator
│   ├── core/
│   │   ├── embedding/embedding.py         # HuggingFace / OpenAI embedding loader
│   │   ├── engine/
│   │   │   ├── engine.py                  # SimpleChatEngine & CondensePlusContextChatEngine
│   │   │   └── retriever.py               # TwoStageRetriever, QueryFusion & RouterRetriever
│   │   ├── ingestion/ingestion.py         # PyMuPDF text extraction, cleaning & chunking
│   │   ├── model/model.py                 # Ollama & OpenAI LLM wrapper + model pulling
│   │   ├── prompt/
│   │   │   ├── qa_prompt.py               # English & Vietnamese system/context prompts
│   │   │   ├── query_gen_prompt.py        # Multi-query generation templates
│   │   │   └── select_prompt.py           # Retriever tool selection prompt
│   │   └── vector_store/vector_store.py   # Vector index wrapper
│   ├── eval/
│   │   ├── qa_generator.py                # Synthetic QA pair dataset generator
│   │   └── __main__.py                    # Retriever & generator evaluation CLI
│   ├── setting/setting.py                 # Pydantic settings (Ollama, Retriever, Ingestion, Storage)
│   ├── test/test.py                       # Test scaffold
│   └── ui/
│       ├── theme.py                       # Custom Gradio light-mode JS & CSS styling
│       └── ui.py                          # Gradio Blocks interface & event callbacks
├── scripts/
│   ├── install.sh                         # App install script
│   ├── install_extra.sh                   # Installs Ollama, Ngrok, uv & syncs dependencies
│   └── run.sh                             # Launch script with optional --ngrok tunneling
├── Dockerfile                             # CUDA-enabled PyTorch + uv container image
├── docker-compose.yml                     # Multi-service setup (app, chromadb, ollama)
├── Makefile                               # Format, lint, deptry, build & clean tasks
├── pyproject.toml                         # Dependencies & tool configuration
├── uv.lock                                # Locked dependency graph
└── LICENSE                                # Apache License 2.0
```

---

## ⚙️ Configuration

All pipeline parameters are centrally defined in [`rag_chatbot/setting/setting.py`](rag_chatbot/setting/setting.py) using Pydantic models:

<details>
<summary><strong>Click to view default settings across Ollama, Retriever, Ingestion, and Storage</strong></summary>

### `OllamaSettings`
| Setting | Default | Description |
| :--- | :--- | :--- |
| `llm` | `llama3:8b-instruct-q8_0` | Default LLM identifier |
| `port` | `11434` | Ollama API port |
| `context_window` | `8000` | Model context window size |
| `chat_token_limit` | `4000` | Conversation memory token budget |
| `temperature` | `0.1` | Sampling temperature |
| `top_k` / `top_p` | `40` / `0.9` | Top-K and nucleus sampling parameters |
| `repeat_penalty` | `1.1` | Repetition penalty |
| `request_timeout` | `300` | Request timeout in seconds |

### `RetrieverSettings`
| Setting | Default | Description |
| :--- | :--- | :--- |
| `num_queries` | `5` | Queries generated by `QueryFusionRetriever` |
| `similarity_top_k` | `20` | Candidate chunks fetched per retriever |
| `retriever_weights` | `[0.4, 0.6]` | BM25 vs. Vector fusion weights |
| `top_k_rerank` | `6` | Final chunks kept after reranking |
| `rerank_llm` | `BAAI/bge-reranker-large` | Cross-encoder reranker model |
| `fusion_mode` | `dist_based_score` | Fusion scoring mode |

### `IngestionSettings`
| Setting | Default | Description |
| :--- | :--- | :--- |
| `embed_llm` | `BAAI/bge-large-en-v1.5` | HuggingFace embedding model |
| `embed_batch_size` | `8` | Embedding batch size |
| `cache_folder` | `data/huggingface` | Local model cache directory |
| `chunk_size` / `chunk_overlap` | `512` / `32` | `SentenceSplitter` chunk size and overlap |

</details>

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

#### Clone the repository

```bash
git clone https://github.com/hareeshwaraa/rag-chatbot.git
cd rag-chatbot
```

#### Install dependencies

Using `uv` directly:

```bash
uv sync --locked
```

Or on Linux, install Ollama, Ngrok, `uv`, and project dependencies together:

```bash
bash ./scripts/install_extra.sh
```

#### Run the application

```bash
uv run python -m rag_chatbot --host localhost
```

Or using the helper script (add `--ngrok` to expose a public tunnel):

```bash
bash ./scripts/run.sh
# With Ngrok:
bash ./scripts/run.sh --ngrok
```

Open your browser at **`http://localhost:7860/`** (or `http://0.0.0.0:7860/` / the Gradio/Ngrok URL printed in the terminal).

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

## 📊 Evaluation Suite

Evaluate retrieval (`Hit Rate`, `MRR`) and generation (`Faithfulness`, `Answer Relevancy`, `Context Relevancy`) quality using `rag_chatbot.eval`:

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

---

## 🌿 Branching Strategy

| Branch | Purpose |
| :--- | :--- |
| `main` | Stable, production-ready codebase and complete documentation |
| `develop` | Integration branch for ongoing features and improvements |
| `feat/rag-pipeline` | Core RAG pipeline, ingestion, embeddings, prompts, and hybrid router retriever |
| `feat/gradio-ui` | Interactive Gradio UI, custom theme, streaming responses, and live logs |
| `feat/eval-suite` | Synthetic QA dataset generator, RAG evaluation runner, and Kaggle notebook |
| `chore/docker-ci` | Dockerfile, Docker Compose stack, Makefile, shell scripts, and GitHub Actions CI |
| `docs/detailed-readme` | Comprehensive documentation and package metadata enhancements |

---

## 📄 License

Distributed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for more information.
