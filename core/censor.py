"""
Censor node — the psychic gate between unconscious and preconscious.

Computes cosine similarity between Id output and Superego prohibitions
to produce an anxiety score. Every Id output is stored in ChromaDB
(collection: id_unconscious) regardless of whether it is repressed —
this is the unconscious archive.
"""

from __future__ import annotations

import os
import uuid

import numpy as np

ANXIETY_THRESHOLD = float(os.getenv("CENSOR_ANXIETY_THRESHOLD", "0.5"))
CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME = "id_unconscious"


class Censor:
    """
    Computes anxiety from semantic overlap between Id impulse and Superego prohibitions,
    and persists every Id output to the id_unconscious ChromaDB collection.

    Supports dependency injection (embedder, chroma_client) for unit testing.
    """

    def __init__(self, *, embedder=None, chroma_client=None) -> None:
        if embedder is None:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(EMBED_MODEL)
        self._embedder = embedder

        if chroma_client is None:
            import chromadb
            chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self._collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    def score(self, id_output: str, superego_prohibitions: str) -> float:
        """
        Embed both texts, compute cosine similarity, store Id output in ChromaDB.
        Returns anxiety ∈ [0, 1].  Higher = more conflicted.
        """
        vecs = self._embedder.encode(
            [id_output, superego_prohibitions], normalize_embeddings=True
        )
        anxiety = float(np.dot(vecs[0], vecs[1]))
        # Clamp to [0, 1] — cosine of normalised vecs can go negative
        anxiety = max(0.0, min(1.0, anxiety))

        # Pass the pre-computed embedding explicitly so ChromaDB never needs
        # to download or run its own default embedding model.
        self._collection.add(
            documents=[id_output],
            embeddings=[vecs[0].tolist()],
            ids=[str(uuid.uuid4())],
            metadatas=[{
                "anxiety_score": anxiety,
                "superego_fragment": superego_prohibitions[:200],
            }],
        )
        return anxiety

    def is_anxious(self, score: float) -> bool:
        return score >= ANXIETY_THRESHOLD

    def query_unconscious(self, query: str, n_results: int = 5) -> list[str]:
        """Retrieve repressed Id outputs closest to the query (free association)."""
        vec = self._embedder.encode([query], normalize_embeddings=True).tolist()
        results = self._collection.query(query_embeddings=vec, n_results=n_results)
        return results.get("documents", [[]])[0]
