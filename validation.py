import re
import numpy as np
import faiss
from rag_pipeline import get_rag_answer, _load_resources

HALLUCINATION_THRESHOLD = 0.35


def split_into_sentences(text: str) -> list:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def validate_answer(answer: str, chunks: list) -> dict:
    _load_resources()

    from rag_pipeline import _model
    model = _model

    if not chunks or not answer:
        return {
            "hallucinated": True,
            "confidence": 0.0,
            "sentence_scores": [],
            "unsupported_sentences": []
        }

    sentences = split_into_sentences(answer)
    if not sentences:
        return {
            "hallucinated": False,
            "confidence": 1.0,
            "sentence_scores": [],
            "unsupported_sentences": []
        }

    sentence_embeddings = model.encode(sentences, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(sentence_embeddings)

    chunk_texts = [c["text"] for c in chunks]
    chunk_embeddings = model.encode(chunk_texts, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(chunk_embeddings)

    sentence_results = []
    unsupported = []

    for i, (sentence, sent_emb) in enumerate(zip(sentences, sentence_embeddings)):
        similarities = np.dot(chunk_embeddings, sent_emb)
        max_score = float(np.max(similarities))
        best_chunk_idx = int(np.argmax(similarities))

        is_supported = max_score >= HALLUCINATION_THRESHOLD

        sentence_results.append({
            "sentence": sentence,
            "max_similarity": round(max_score, 4),
            "supported": is_supported,
            "best_source": chunks[best_chunk_idx]["source"] if is_supported else None
        })

        if not is_supported:
            unsupported.append(sentence)

    all_scores = [r["max_similarity"] for r in sentence_results]
    confidence = round(float(np.mean(all_scores)), 4) if all_scores else 0.0
    hallucinated = len(unsupported) > 0

    return {
        "hallucinated": hallucinated,
        "confidence": confidence,
        "sentence_scores": sentence_results,
        "unsupported_sentences": unsupported
    }


def get_agritrust_answer(query: str) -> dict:
    rag_result = get_rag_answer(query)
    answer = rag_result["answer"]
    chunks = rag_result.get("chunks", [])

    if "Insufficient information" in answer or not chunks:
        validation = {
            "hallucinated": False,
            "confidence": 1.0,
            "sentence_scores": [],
            "unsupported_sentences": [],
            "note": "Validation skipped - no retrieval context available"
        }
    else:
        validation = validate_answer(answer, chunks)

    return {
        "mode": "AGRITRUST",
        "query": query,
        "answer": answer,
        "sources": rag_result.get("sources", []),
        "hallucinated": validation["hallucinated"],
        "confidence": validation["confidence"],
        "sentence_scores": validation["sentence_scores"],
        "unsupported_sentences": validation["unsupported_sentences"]
    }