# Project 14 — RAG Question Answering System
**Course:** PCCCS671 | **Category:** LLMs / Prompt Engineering / RAG

## What This Does
Builds a Retrieval-Augmented Generation (RAG) pipeline that answers questions
from a Wikipedia-based knowledge base (SQuAD dataset), with measurably fewer
hallucinations than a plain LLM.

## Architecture
```
Documents → Chunker → Embeddings → FAISS Index
                                        ↓
Question ──────────────────────→ Retriever (top-5)
                                        ↓
                              Context + Question → LLM → Answer + Sources
```

## Setup

### 1. Clone / create project folder
```bash
mkdir rag_qa && cd rag_qa
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up API token
```bash
cp .env.example .env
# Edit .env and add your HuggingFace token
# Get it free at: https://huggingface.co/settings/tokens
```

### 5. Run the pipeline
```bash
python rag_pipeline.py
```
On first run it will:
- Download SQuAD dataset (~50MB, cached after)
- Build FAISS index (~1-2 min, saved for reuse)
- Ask you: interactive demo OR evaluation

---

## Optional: React Frontend

### Backend (FastAPI)
```bash
pip install fastapi uvicorn
uvicorn api:app --reload --port 8000
```

### Frontend (React)
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

---

## Evaluation Results (example)
| Metric        | RAG Pipeline | Plain LLM |
|---------------|:------------:|:---------:|
| Exact Match % | ~38          | ~22       |
| F1 Score %    | ~56          | ~38       |

Results saved to `evaluation_results.json` after running evaluation mode.

---

## File Structure
```
rag_qa/
├── rag_pipeline.py      ← core RAG pipeline (all-in-one)
├── api.py               ← FastAPI backend
├── requirements.txt
├── .env.example
├── faiss_index/         ← auto-created after first run
├── evaluation_results.json  ← auto-created after evaluation
└── frontend/
    └── src/
        └── App.jsx      ← React chat UI
```

## Tech Stack
| Component       | Tool                              |
|-----------------|-----------------------------------|
| Embeddings      | sentence-transformers/all-MiniLM  |
| Vector DB       | FAISS (local)                     |
| LLM             | Mistral-7B via HuggingFace Hub    |
| Orchestration   | LangChain                         |
| Dataset         | SQuAD v1.1                        |
| API (optional)  | FastAPI                           |
| UI (optional)   | React + Vite                      |

## Key Concept (for your report)
RAG reduces hallucination by grounding the LLM's response in retrieved
passages. The model is instructed to answer *only* from the provided context,
making it verifiable — every answer traces back to a specific source passage.
