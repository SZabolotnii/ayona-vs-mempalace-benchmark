"""
Okapi BM25 implementation for document retrieval.

Parameters match the standard Okapi BM25 formula:
  k1=1.5 (term frequency saturation)
  b=0.75 (document length normalization)
"""
import math
import re
from collections import Counter
from typing import List, Tuple


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75,
                 tokenize_fn=None):
        self.k1, self.b = k1, b
        self._tokenize = tokenize_fn or tokenize
        self.corpus = [self._tokenize(doc) for doc in corpus]
        self.N = len(self.corpus)
        self.avgdl = sum(len(d) for d in self.corpus) / max(self.N, 1)
        self.df: Counter = Counter()
        for doc in self.corpus:
            for w in set(doc):
                self.df[w] += 1
        self.tf = [Counter(doc) for doc in self.corpus]

    def score(self, query_tokens: List[str], idx: int) -> float:
        dl = len(self.corpus[idx])
        s = 0.0
        for q in query_tokens:
            if q not in self.df:
                continue
            idf = math.log(
                (self.N - self.df[q] + 0.5) / (self.df[q] + 0.5) + 1
            )
            tf = self.tf[idx].get(q, 0)
            s += (
                idf
                * tf
                * (self.k1 + 1)
                / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            )
        return s

    def search(self, query: str, top_k: int = 30) -> List[Tuple[float, int]]:
        tokens = self._tokenize(query)
        scores = [(self.score(tokens, i), i) for i in range(self.N)]
        scores.sort(reverse=True)
        return scores[:top_k]
