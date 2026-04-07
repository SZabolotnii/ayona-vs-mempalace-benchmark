"""
Local embedding using ChromaDB's default model (all-MiniLM-L6-v2).
Same model as MemPalace for fair apple-to-apple comparison.
"""
from typing import List

import numpy as np


class LocalEmbedder:
    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._ef = DefaultEmbeddingFunction()

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        embs = self._ef(texts)
        arr = np.array(embs, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-10)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def health_check(self) -> bool:
        return True
