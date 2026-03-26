"""
FastAPI backend — serves RAG answers over HTTP
So your React frontend can call it.

Run with:
    uvicorn api:app --reload --port 8000

Install extra:
    pip install fastapi uvicorn
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_pipeline import (
    load_squad_documents, chunk_documents,
    build_or_load_index, build_retriever,
    build_llm, rag_answer, plain_answer
)

app = FastAPI(title="RAG QA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup: build pipeline once ──────────────
print("Building RAG pipeline...")
docs      = load_squad_documents()
chunks    = chunk_documents(docs)
vs        = build_or_load_index(chunks)
retriever = build_retriever(vs)
llm       = build_llm()
print("Pipeline ready.")


# ── Request / Response models ──────────────────
class QuestionRequest(BaseModel):
    question: str
    mode: str = "rag"   # "rag" or "plain"


class AnswerResponse(BaseModel):
    question: str
    answer: str
    mode: str
    sources: list = []


# ── Endpoints ─────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "RAG QA API is running"}


@app.post("/ask", response_model=AnswerResponse)
def ask(req: QuestionRequest):
    if req.mode == "rag":
        answer, sources = rag_answer(req.question, retriever, llm)
        return AnswerResponse(
            question=req.question,
            answer=answer,
            mode="rag",
            sources=sources
        )
    else:
        answer = plain_answer(req.question, llm)
        return AnswerResponse(
            question=req.question,
            answer=answer,
            mode="plain",
            sources=[]
        )


@app.get("/health")
def health():
    return {"status": "healthy"}
