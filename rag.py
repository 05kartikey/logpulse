"""Minimal RAG: PDF -> chunks -> MiniLM embeddings -> FAISS -> top-k -> llm.ask."""
from functools import lru_cache

import faiss
import numpy as np
from pypdf import PdfReader

from llm import ask


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def load_pdf(file) -> str:
    """Accepts a path or a file-like object (e.g. Streamlit upload)."""
    reader = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    step = size - overlap
    return [text[i : i + size] for i in range(0, max(len(text), 1), step) if text[i : i + size].strip()]


def embed(texts: list[str]) -> np.ndarray:
    vecs = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


class RAGIndex:
    def __init__(self, chunks: list[str]):
        if not chunks:
            raise ValueError("No text extracted from document.")
        self.chunks = chunks
        vecs = embed(chunks)
        self.index = faiss.IndexFlatIP(vecs.shape[1])  # cosine sim (vectors normalized)
        self.index.add(vecs)

    @classmethod
    def from_pdf(cls, file, **chunk_kwargs) -> "RAGIndex":
        return cls(chunk_text(load_pdf(file), **chunk_kwargs))

    def retrieve(self, query: str, k: int = 4) -> list[tuple[str, float]]:
        scores, ids = self.index.search(embed([query]), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def answer(self, query: str, k: int = 4, prefer: str = "groq") -> tuple[str, list[tuple[str, float]]]:
        hits = self.retrieve(query, k)
        context = "\n\n---\n\n".join(c for c, _ in hits)
        prompt = f"Answer using only the context below. If it isn't there, say so.\n\nContext:\n{context}\n\nQuestion: {query}"
        return ask(prompt, prefer=prefer), hits


if __name__ == "__main__":
    import sys

    idx = RAGIndex.from_pdf(sys.argv[1])
    ans, _ = idx.answer(sys.argv[2] if len(sys.argv) > 2 else "Summarize this document.")
    print(ans)
