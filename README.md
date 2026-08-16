# 📊 Reliance Financial Reports RAG System

A Retrieval-Augmented Generation (RAG) assistant designed for analyzing Reliance Industries Limited (RIL) quarterly financial reports (Q1–Q4 FY2025-26). The system extracts evidence directly from the uploaded financial reports, provides grounded answers, cites source filenames and page numbers, and refuses out-of-scope or unanswerable questions.

---

## 1. Project Overview

This project provides an end-to-end RAG application to query Reliance financial report PDFs located in `data/`. The system relies strictly on document context retrieved from ChromaDB vector store.

Key Features:
- **Strict Grounding:** Answers are generated using ONLY retrieved document context.
- **Source Transparency:** Every answer cites source document filenames and 1-indexed page numbers.
- **Honest Refusal:** Out-of-scope or trap questions produce an explicit refusal statement rather than hallucinations.
- **Configurable Models:** Primary support for local Ollama models (`nomic-embed-text`, `llama3.2:3b`) with optional OpenAI support (`text-embedding-3-small`, `gpt-4o`).
- **Dual Interfaces:** Streamlit UI for interactive visual research and FastAPI backend for programmatic integrations.

---

## 2. RAG Architecture

```text
PDF Reports (data/*.pdf)
       │
       ▼
Page-aware Extraction (pypdf, 1-indexed page metadata)
       │
       ▼
Recursive Chunking (1000 chars, 150 overlap)
       │
       ▼
Vector Embeddings (Ollama / OpenAI / Chroma)
       │
       ▼
Persistent ChromaDB Vector Store (chroma_db/)
       │
       ▼
Question Embedding & Top-K Vector Search
       │
       ▼
Grounded Prompt Construction (System instructions + Retrieved context)
       │
       ▼
LLM Answer Generation + Source Citations
```

---

## 3. Technologies Used

- **Language:** Python 3.10+
- **Document Processing:** `pypdf`
- **Text Chunking:** Custom `RecursiveCharacterTextSplitter` (1000 char size, 150 char overlap)
- **Vector Database:** Persistent `chromadb` (Cosine distance metric)
- **Local Models (Default):** Ollama (`nomic-embed-text` for embeddings, `llama3.2:3b` for generation)
- **Optional API Models:** OpenAI (`text-embedding-3-small`, `gpt-4o`)
- **Frontend UI:** Streamlit (Monochrome modern financial research dashboard)
- **REST API:** FastAPI & Uvicorn

---

## 4. Source Documents

The project programmatically ingests all Reliance PDF financial reports in `data/`:
1. `MediaRelease-RILQ1FY2025-26FinancialandOperationalPerformance.pdf` (34 pages)
2. `Media_Release_RIL_Q2_FY2025-26_Financial_and_Operational_Performance.pdf` (40 pages)
3. `Media_Release_RIL_Q3_FY2025-26_Financial_and_Operational_Performance.pdf` (36 pages)
4. `24042026_Media_Release_RIL_Q4_FY2025-26_Financial_and_Operational_Performance.pdf` (42 pages)

Total Dataset Scope: **152 pages** across 4 quarters of FY2025-26.

---

## 5. Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Ollama (for local model execution)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

### 3. Ollama Setup (Local Mode - Recommended)
Install Ollama from [ollama.com](https://ollama.com) and pull the recommended models:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```
Ensure the Ollama server is running locally on `http://localhost:11434`.

---

## 6. Environment Variables

Configure parameters in `.env`:

```env
# Primary LLM / Embedding Provider: 'ollama' or 'openai'
RAG_PROVIDER=ollama

# Ollama Settings
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_LLM_MODEL=llama3.2:3b

# OpenAI Settings (Optional)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o

# Vector Store Settings
CHROMA_DB_DIR=./chroma_db
CHROMA_COLLECTION_NAME=reliance_financial_reports
RAG_TOP_K=6
```

---

## 7. Document Ingestion

Run the ingestion script to process the PDFs in `data/`, generate embeddings, and populate ChromaDB:

```bash
python ingest.py
```

### Ingestion Output Example:
```text
Discovered 4 Reliance financial report PDF(s) under 'data':
 - 24042026_Media_Release_RIL_Q4_FY2025-26_Financial_and_Operational_Performance.pdf
 - MediaRelease-RILQ1FY2025-26FinancialandOperationalPerformance.pdf
 - Media_Release_RIL_Q2_FY2025-26_Financial_and_Operational_Performance.pdf
 - Media_Release_RIL_Q3_FY2025-26_Financial_and_Operational_Performance.pdf

Processing Summary:
 - Total PDFs processed: 4
 - Total pages extracted: 152
 - Total chunks created: 402
 - Embedding provider: ollama

Ingestion successfully completed!
 - Collection Name: reliance_financial_reports
 - Stored Chunks: 402
 - Database Directory: C:\RAG\supplychain-rag\chroma_db
```

---

## 8. Running the Streamlit UI

Launch the Streamlit web dashboard:

```bash
streamlit run app.py
```

Open the local browser URL (usually `http://localhost:8501`).

Features:
- View collection status, document count, and active model configuration.
- Interactive query box and `top_k` chunk count slider.
- Clear answer presentation with expandable source citations showing exact document filename and page numbers.
- One-click "Re-index" button.

---

## 9. Running the FastAPI Backend

Start the FastAPI REST API server:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API documentation will be available at `http://localhost:8000/docs`.

### API Endpoints

#### 1. Health Check
`GET /health`
```json
{
  "status": "ok"
}
```

#### 2. System Stats
`GET /stats`
```json
{
  "status": "ready",
  "document_count": 4,
  "chunk_count": 402,
  "collection_name": "reliance_financial_reports",
  "embedding_provider": "ollama",
  "embedding_model": "nomic-embed-text",
  "llm_model": "llama3.2:3b",
  "database_location": "C:\\RAG\\supplychain-rag\\chroma_db"
}
```

#### 3. Ingest Documents
`POST /ingest`
Triggers document processing pipeline programmatically.

#### 4. Query RAG
`POST /ask`
Request Payload:
```json
{
  "question": "What was the consolidated revenue for Reliance in Q4 FY2025-26?",
  "top_k": 6
}
```

Response:
```json
{
  "answer": "...",
  "sources": [
    {
      "file": "24042026_Media_Release_RIL_Q4_FY2025-26_Financial_and_Operational_Performance.pdf",
      "page": 1,
      "text": "..."
    }
  ]
}
```

---

## 10. Core Design Rationale

### Chunking Strategy
- **Chunk Size:** 1000 characters
- **Chunk Overlap:** 150 characters
- **Rationale:** Financial disclosures contain concise tabular and narrative summaries per section. A 1000-character window captures full financial metric statements (revenue, EBITDA, net profit, segment breakdown) without fragmenting key figures across chunks.

### Retrieval Strategy
- Top-K default set to 6.
- Cosine distance matching over normalized vectors.
- Embeddings for queries use the exact same embedding model as ingestion to ensure metric space alignment.

### Grounding & Refusal Strategy
- System prompt strictly instructs the LLM to restrict answers to supplied context.
- If retrieved context does not contain evidence for the user query, the LLM is mandated to return: `"The requested information is not available in the uploaded documents."`
- No hardcoded string matches or hardcoded question branches exist in the Python code.

---

## 11. Project Structure

```text
supplychain-rag/
│
├── api/
│   └── main.py                # FastAPI backend endpoints (/health, /stats, /ingest, /ask)
│
├── data/                      # Source Reliance PDF files
│   ├── MediaRelease-RILQ1FY2025-26FinancialandOperationalPerformance.pdf
│   ├── Media_Release_RIL_Q2_FY2025-26_Financial_and_Operational_Performance.pdf
│   ├── Media_Release_RIL_Q3_FY2025-26_Financial_and_Operational_Performance.pdf
│   └── 24042026_Media_Release_RIL_Q4_FY2025-26_Financial_and_Operational_Performance.pdf
│
├── chroma_db/                 # Persistent ChromaDB vector database
├── screenshots/               # Application UI and API screenshots
├── .env.example               # Template for environment variables
├── .gitignore                 # Git ignore rules
├── app.py                     # Streamlit frontend UI
├── ingest.py                  # PDF discovery, parsing, chunking & vector ingestion module
├── rag.py                     # Retrieval & grounded LLM generation core engine
├── requirements.txt           # Python dependencies
└── README.md                  # Comprehensive project documentation
```

---

## 12. Verification & Testing

Verify system compilation and health:
```bash
# Verify Python syntax
python -m py_compile app.py ingest.py rag.py api/main.py

# Execute ingestion
python ingest.py

# Test RAG query CLI
python rag.py "What was the consolidated revenue for Reliance in Q3 FY2025-26?"
```
