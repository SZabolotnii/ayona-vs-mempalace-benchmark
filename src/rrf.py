"""
Reciprocal Rank Fusion (RRF).

Combines two ranked lists into a single fused ranking.
Reference: Cormack, Clarke & Buettcher (2009), k=60.
"""
from collections import defaultdict
from typing import List, Tuple

RRF_K = 60


def rrf_fuse(
    list_a: List[Tuple[float, int]],
    list_b: List[Tuple[float, int]],
    k: int = RRF_K,
) -> List[Tuple[int, float]]:
    """Fuse two ranked lists using Reciprocal Rank Fusion.

    Each input list contains (score, document_index) tuples sorted by score desc.
    Returns [(document_index, fused_score)] sorted by fused_score desc.
    """
    fused: dict = defaultdict(float)
    for rank, (_score, idx) in enumerate(list_a):
        fused[idx] += 1.0 / (k + rank + 1)
    for rank, (_score, idx) in enumerate(list_b):
        fused[idx] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])
