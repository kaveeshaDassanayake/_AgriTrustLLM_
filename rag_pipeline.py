import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq

VECTOR_STORE_DIR = "vector_store"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
SIMILARITY_THRESHOLD = 0.25
MODEL = "llama-3.3-70b-versatile"

_model = None
_index = None
_metadata = None
_groq_client = None


def _load_resources():
    global _model, _index, _metadata, _groq_client

    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)

    if _index is None:
        index_path = os.path.join(VECTOR_STORE_DIR, "index.faiss")
        meta_path = os.path.join(VECTOR_STORE_DIR, "metadata.pkl")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                "FAISS index not found. Please run 'python ingest.py' first."
            )
        _index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            _metadata = pickle.load(f)

    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def retrieve_chunks(query: str, top_k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> list:
    _load_resources()

    query_embedding = _model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = _index.search(query_embedding, top_k * 2)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if float(score) < threshold:
            continue
        chunk_data = _metadata[idx].copy()
        chunk_data["score"] = float(score)
        results.append(chunk_data)

    return results[:top_k]


def get_rag_answer(query: str) -> dict:
    _load_resources()

    chunks = retrieve_chunks(query)

    if not chunks:
        return {
            "mode": "RAG",
            "query": query,
            "answer": "Insufficient information: No relevant agricultural information was found in the knowledge base for your query.",
            "sources": [],
            "chunks": []
        }

    context_parts = []
    sources = []
    for i, chunk in enumerate(chunks):
        context_parts.append(f"[Source {i+1} - {chunk['crop']} ({chunk['source']})]\n{chunk['text']}")
        source_entry = f"{chunk['crop']} ({chunk['source']})"
        if source_entry not in sources:
            sources.append(source_entry)

    context = "\n\n".join(context_parts)

    system_prompt = (
        "You are AgriTrustLLM, an agricultural advisory assistant. "
        "Answer the user's question using ONLY the provided context. "
        "Do not add information that is not in the context. "
        "If the context does not contain enough information to answer, "
        "respond with 'Insufficient information' and briefly explain what is missing. "
        "Be concise, factual, and helpful."
    )

    user_message = f"Context:\n{context}\n\nQuestion: {query}"

    try:
        response = _groq_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            max_tokens=500,
            temperature=0.2
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Error generating response: {str(e)}"

    return {
        "mode": "RAG",
        "query": query,
        "answer": answer,
        "sources": sources,
        "chunks": chunks
    }