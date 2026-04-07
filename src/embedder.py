"""
E5 embedding client for semantic search.

Connects to a local embedding service (e.g., intfloat/multilingual-e5-small)
via OpenAI-compatible /v1/embeddings endpoint.
"""
from typing import List

import numpy as np
import requests


class E5Embedder:
    def __init__(
        self, url: str = "http://localhost:8000", batch_size: int = 64, timeout: float = 60
    ):
        self.url = url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = requests.post(
                f"{self.url}/v1/embeddings",
                json={"input": batch, "model": "e5"},
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            embs = [d["embedding"] for d in sorted(data, key=lambda x: x["index"])]
            all_embs.extend(embs)
        arr = np.array(all_embs, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-10)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def health_check(self) -> bool:
        try:
            r = requests.get(f"{self.url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False
