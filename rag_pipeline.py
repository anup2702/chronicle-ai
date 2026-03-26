"""
RAG Question Answering Pipeline
Project 14 - PCCCS671

Requirements:
    pip install langchain langchain-community faiss-cpu sentence-transformers
                datasets openai python-dotenv tqdm

Usage:
    python rag_pipeline.py
"""

import os
import json
from dotenv import load_dotenv
from tqdm import tqdm
from datasets import load_dataset

# LangChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.prompts import PromptTemplate

# For LLM — uses HuggingFace Inference API (free)
# Swap to OpenAI if you have a key
from langchain_community.llms import HuggingFaceHub

load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"   # free, runs locally
LLM_MODEL     = "mistralai/Mistral-7B-Instruct-v0.2"       # free HuggingFace Hub
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
TOP_K         = 5
INDEX_PATH    = "faiss_index"
EVAL_SAMPLES  = 50   # number of SQuAD questions to evaluate


# ─────────────────────────────────────────────
# STEP 1: LOAD & CHUNK DOCUMENTS
# ─────────────────────────────────────────────
def load_squad_documents():
    """Load SQuAD v1.1 contexts as LangChain Documents."""
    print("\n[1/5] Loading SQuAD dataset...")
    dataset = load_dataset("rajpurkar/squad", split="train[:2000]")  # first 2000 rows

    # Deduplicate contexts
    seen = set()
    docs = []
    for row in dataset:
        ctx = row["context"].strip()
        if ctx not in seen:
            seen.add(ctx)
            docs.append(Document(
                page_content=ctx,
                metadata={"title": row["title"]}
            ))
    print(f"    Loaded {len(docs)} unique passages.")
    return docs


def chunk_documents(docs):
    """Split documents into smaller chunks."""
    print("\n[2/5] Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"    Created {len(chunks)} chunks from {len(docs)} documents.")
    return chunks


# ─────────────────────────────────────────────
# STEP 2: EMBED & STORE IN FAISS
# ─────────────────────────────────────────────
def build_or_load_index(chunks):
    """Create FAISS vector index, or load if it already exists."""
    print("\n[3/5] Building vector index...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    if os.path.exists(INDEX_PATH):
        print(f"    Loading existing index from '{INDEX_PATH}'...")
        vectorstore = FAISS.load_local(
            INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        print("    Creating new index (this takes ~1-2 min)...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(INDEX_PATH)
        print(f"    Index saved to '{INDEX_PATH}'.")
    return vectorstore


# ─────────────────────────────────────────────
# STEP 3: RETRIEVER
# ─────────────────────────────────────────────
def build_retriever(vectorstore):
    """Return a retriever that fetches top-K relevant chunks."""
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )
    return retriever


# ─────────────────────────────────────────────
# STEP 4: LLM + PROMPT TEMPLATE
# ─────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise question-answering assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't know based on the provided context."
Keep your answer concise — 1 to 3 sentences.

Context:
{context}

Question: {question}

Answer:"""
)

PLAIN_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""Answer the following question as best you can.
Keep your answer concise — 1 to 3 sentences.

Question: {question}

Answer:"""
)


def build_llm():
    """Load LLM from HuggingFace Hub (free). Needs HUGGINGFACEHUB_API_TOKEN in .env"""
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise ValueError(
            "Set HUGGINGFACEHUB_API_TOKEN in your .env file.\n"
            "Get a free token at: https://huggingface.co/settings/tokens"
        )
    llm = HuggingFaceHub(
        repo_id=LLM_MODEL,
        huggingfacehub_api_token=hf_token,
        model_kwargs={
            "temperature": 0.1,
            "max_new_tokens": 150,
            "return_full_text": False
        }
    )
    return llm


# ─────────────────────────────────────────────
# STEP 5: RAG ANSWER FUNCTION
# ─────────────────────────────────────────────
def rag_answer(question, retriever, llm):
    """
    Retrieve relevant chunks, then pass to LLM.
    Returns: (answer, list of source passages)
    """
    # Retrieve
    retrieved_docs = retriever.get_relevant_documents(question)
    context = "\n\n".join([d.page_content for d in retrieved_docs])

    # Generate
    prompt = RAG_PROMPT.format(context=context, question=question)
    answer = llm(prompt).strip()

    sources = [
        {"title": d.metadata.get("title", "Unknown"), "passage": d.page_content[:200] + "..."}
        for d in retrieved_docs
    ]
    return answer, sources


def plain_answer(question, llm):
    """Answer without any retrieval (baseline for comparison)."""
    prompt = PLAIN_PROMPT.format(question=question)
    return llm(prompt).strip()


# ─────────────────────────────────────────────
# STEP 6: EVALUATION
# ─────────────────────────────────────────────
def normalize(text):
    """Lowercase and strip punctuation for comparison."""
    import string
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def exact_match(pred, gold):
    return int(normalize(pred) == normalize(gold))


def f1_score(pred, gold):
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate(retriever, llm, n=EVAL_SAMPLES):
    """
    Run evaluation on n SQuAD questions.
    Compare RAG vs plain LLM on Exact Match and F1.
    Saves results to evaluation_results.json
    """
    print(f"\n[5/5] Evaluating on {n} SQuAD questions...")
    dataset = load_dataset("rajpurkar/squad", split="validation")
    samples = list(dataset.select(range(n)))

    results = []
    rag_em_total, rag_f1_total = 0, 0
    plain_em_total, plain_f1_total = 0, 0

    for i, row in enumerate(tqdm(samples, desc="Evaluating")):
        question   = row["question"]
        gold       = row["answers"]["text"][0]  # first gold answer

        rag_ans, sources = rag_answer(question, retriever, llm)
        plain_ans        = plain_answer(question, llm)

        r_em  = exact_match(rag_ans, gold)
        r_f1  = f1_score(rag_ans, gold)
        p_em  = exact_match(plain_ans, gold)
        p_f1  = f1_score(plain_ans, gold)

        rag_em_total    += r_em
        rag_f1_total    += r_f1
        plain_em_total  += p_em
        plain_f1_total  += p_f1

        results.append({
            "question":    question,
            "gold":        gold,
            "rag_answer":  rag_ans,
            "plain_answer":plain_ans,
            "rag_em":      r_em,
            "rag_f1":      round(r_f1, 3),
            "plain_em":    p_em,
            "plain_f1":    round(p_f1, 3),
            "sources":     sources
        })

    summary = {
        "n_samples":    n,
        "rag_em":       round(rag_em_total / n * 100, 1),
        "rag_f1":       round(rag_f1_total / n * 100, 1),
        "plain_em":     round(plain_em_total / n * 100, 1),
        "plain_f1":     round(plain_f1_total / n * 100, 1),
    }

    print("\n" + "="*45)
    print(f"  {'Metric':<20} {'RAG':>8} {'Plain LLM':>10}")
    print("-"*45)
    print(f"  {'Exact Match (EM %)':<20} {summary['rag_em']:>8} {summary['plain_em']:>10}")
    print(f"  {'F1 Score (%)':<20} {summary['rag_f1']:>8} {summary['plain_f1']:>10}")
    print("="*45)

    with open("evaluation_results.json", "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print("\n    Full results saved to evaluation_results.json")
    return summary


# ─────────────────────────────────────────────
# INTERACTIVE DEMO
# ─────────────────────────────────────────────
def interactive_demo(retriever, llm):
    """Simple CLI chat loop."""
    print("\n" + "="*50)
    print("  RAG QA Demo  |  type 'quit' to exit")
    print("="*50)
    while True:
        question = input("\n❓ Your question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        answer, sources = rag_answer(question, retriever, llm)
        print(f"\n💬 Answer: {answer}")
        print(f"\n📄 Sources used:")
        for i, s in enumerate(sources[:3], 1):
            print(f"   [{i}] {s['title']}: {s['passage'][:120]}...")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Build pipeline
    docs      = load_squad_documents()
    chunks    = chunk_documents(docs)
    vs        = build_or_load_index(chunks)
    retriever = build_retriever(vs)

    print("\n[4/5] Loading LLM...")
    llm = build_llm()
    print("    LLM ready.")

    # Quick test
    print("\n--- Quick Test ---")
    q = "Who was the first president of the United States?"
    ans, srcs = rag_answer(q, retriever, llm)
    print(f"Q: {q}")
    print(f"A: {ans}")

    # Choose mode
    print("\nWhat would you like to do?")
    print("  1. Interactive demo (ask questions)")
    print("  2. Run evaluation (RAG vs plain LLM)")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        interactive_demo(retriever, llm)
    elif choice == "2":
        evaluate(retriever, llm)
    else:
        print("Invalid choice. Exiting.")
