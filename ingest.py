"""
ingest.py - Run this ONCE to build the FAISS vector index from your PDFs.
Place all your crop PDF files inside the /data folder, then run:
    python ingest.py
"""

import os
import pickle
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF

DATA_DIR = "data"
VECTOR_STORE_DIR = "vector_store"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def build_index():
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    pdf_files = list(Path(DATA_DIR).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{DATA_DIR}/' folder.")
        print("Please add your crop PDF files there and run again.")
        return

    print(f"Found {len(pdf_files)} PDF(s): {[f.name for f in pdf_files]}")
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_chunks = []
    all_metadata = []

    for pdf_path in pdf_files:
        crop_name = pdf_path.stem.replace("_", " ").replace("-", " ").title()
        print(f"Processing: {pdf_path.name} -> Crop: {crop_name}")

        text = extract_text_from_pdf(str(pdf_path))
        if not text.strip():
            print(f"  WARNING: No text extracted from {pdf_path.name}")
            continue

        chunks = chunk_text(text)
        print(f"  Extracted {len(chunks)} chunks")

        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "source": pdf_path.name,
                "crop": crop_name,
                "text": chunk
            })

    if not all_chunks:
        print("No text chunks found. Check your PDFs.")
        return

    print(f"\nEmbedding {len(all_chunks)} total chunks...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings, dtype="float32")

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(VECTOR_STORE_DIR, "index.faiss"))
    with open(os.path.join(VECTOR_STORE_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump(all_metadata, f)

    print(f"\nDone! Index saved to '{VECTOR_STORE_DIR}/'")
    print(f"Total chunks indexed: {len(all_chunks)}")
    print("You can now run the app: python app.py")


if __name__ == "__main__":
    build_index()