#!/usr/bin/env python3
"""
LongMemEval benchmark adapter: BM25 + E5 + RRF hybrid retrieval.

Indexes LongMemEval conversation sessions and evaluates retrieval
against ground truth session IDs.

Usage:
  # BM25 only (no embedder needed):
  python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode bm25

  # BM25 + temporal date parsing:
  python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode bm25_temporal

  # BM25 + keyword overlap boosting:
  python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode bm25_kw

  # BM25 + temporal + keyword (enhanced):
  python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode enhanced

  # Hybrid BM25 + E5 (requires local embedder at --embedder-url):
  python src/lme_adapter.py data/longmemeval_s_cleaned.json --mode hybrid \
    --embedder-url http://localhost:8000
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from bm25 import BM25
from embedder import E5Embedder
from enhancements import (
    keyword_boost_scores,
    parse_temporal_range,
    temporal_boost_scores,
)
from metrics import aggregate_by_category, aggregate_metrics, recall_at_k, mrr
from rrf import rrf_fuse


def load_lme(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_session_corpus(item: dict) -> Tuple[List[str], List[str]]:
    """One document per session (concatenated turns)."""
    texts = []
    session_ids = item["haystack_session_ids"]
    for session in item["haystack_sessions"]:
        if isinstance(session, list):
            parts = [f"[{t.get('role', '')}] {t.get('content', '')}" for t in session]
            texts.append("\n".join(parts))
        elif isinstance(session, str):
            texts.append(session)
        else:
            texts.append(str(session))
    return texts, session_ids


def run_benchmark(
    data: list,
    mode: str = "hybrid",
    embedder: E5Embedder = None,
    top_k: int = 10,
    limit: int = 0,
    verbose: bool = False,
    language: str = "en",
    tokenize_fn=None,
) -> list:
    if limit > 0:
        data = data[:limit]

    # Select language-specific enhancement functions
    if language == "uk":
        from uk_enhancements import (
            parse_temporal_range_uk as _parse_temporal_range,
            temporal_boost_scores_uk as _temporal_boost_scores,
            keyword_boost_scores_uk as _keyword_boost_scores,
        )
    else:
        _parse_temporal_range = parse_temporal_range
        _temporal_boost_scores = temporal_boost_scores
        _keyword_boost_scores = keyword_boost_scores

    results = []
    total = len(data)
    t0 = time.time()

    use_temporal = mode in ("bm25_temporal", "enhanced", "enhanced_hybrid")
    use_kw = mode in ("bm25_kw", "enhanced", "enhanced_hybrid")
    use_bm25 = mode in ("bm25", "bm25_temporal", "bm25_kw", "enhanced", "hybrid", "enhanced_hybrid")
    use_vector = mode in ("vector", "hybrid", "enhanced_hybrid")

    for qi, item in enumerate(data):
        question = item["question"]
        question_type = item["question_type"]
        relevant_ids = item["answer_session_ids"]
        texts, session_ids = build_session_corpus(item)
        session_dates = item.get("haystack_dates", [])
        question_date = item.get("question_date", "")

        # BM25 (with optional custom tokenizer for lemmatization)
        bm25 = BM25(texts, tokenize_fn=tokenize_fn) if use_bm25 else None
        bm25_hits = bm25.search(question, top_k=30) if bm25 else []

        # Temporal boosting
        if use_temporal and bm25_hits and question_date:
            t_range = _parse_temporal_range(question, question_date)
            if t_range:
                bm25_hits = _temporal_boost_scores(bm25_hits, session_dates, t_range)

        # Keyword overlap boosting
        if use_kw and bm25_hits:
            if language == "uk":
                bm25_hits = _keyword_boost_scores(bm25_hits, question, texts,
                                                   tokenize_fn=tokenize_fn)
            else:
                bm25_hits = _keyword_boost_scores(bm25_hits, question, texts)

        # Vector search
        vec_hits = []
        if use_vector and embedder is not None:
            corpus_embs = embedder.embed_batch(texts)
            q_emb = embedder.embed_query(question)
            scores = corpus_embs @ q_emb
            top_idx = np.argsort(-scores)[:30]
            vec_hits = [(float(scores[i]), int(i)) for i in top_idx]

        # Ranking
        if mode in ("hybrid", "enhanced_hybrid"):
            ranked = rrf_fuse(bm25_hits, vec_hits)
        elif mode in ("bm25", "bm25_temporal", "bm25_kw", "enhanced"):
            ranked = [(idx, score) for score, idx in bm25_hits]
        elif mode == "vector":
            ranked = [(idx, score) for score, idx in vec_hits]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        retrieved_ids = [session_ids[idx] for idx, _ in ranked[:top_k]]

        results.append({
            "question_id": item.get("question_id", qi),
            "question": question,
            "question_type": question_type,
            "relevant_ids": relevant_ids,
            "retrieved_ids": retrieved_ids,
            "hit_at_1": recall_at_k(retrieved_ids, relevant_ids, 1) > 0,
            "hit_at_5": recall_at_k(retrieved_ids, relevant_ids, 5) > 0,
            "hit_at_10": recall_at_k(retrieved_ids, relevant_ids, 10) > 0,
            "mrr": mrr(retrieved_ids, relevant_ids),
        })

        if verbose and (qi + 1) % 50 == 0:
            elapsed = time.time() - t0
            r5 = sum(1 for r in results if r["hit_at_5"]) / len(results)
            print(f"  [{qi+1}/{total}] R@5={r5:.3f} ({elapsed:.1f}s)")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="LongMemEval benchmark — BM25 + E5 + RRF hybrid retrieval"
    )
    parser.add_argument("data_file", help="Path to longmemeval_s_cleaned.json")
    parser.add_argument(
        "--mode",
        choices=["bm25", "bm25_temporal", "bm25_kw", "enhanced", "vector", "hybrid", "enhanced_hybrid"],
        default="enhanced",
    )
    parser.add_argument("--embedder-url", default="http://localhost:8000")
    parser.add_argument("--local-embed", action="store_true",
                        help="Use local all-MiniLM-L6-v2 (same as MemPalace). Requires: pip install chromadb")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="Limit questions (0=all)")
    parser.add_argument("--out", default="results/ayona_bm25_500q.json")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--language", choices=["en", "uk"], default="en",
                        help="Language of the dataset (en=English, uk=Ukrainian)")
    parser.add_argument("--lemmatize", action="store_true",
                        help="Use pymorphy2 lemmatization (--language uk only). "
                             "Requires: pip install pymorphy2 pymorphy2-dicts-uk")
    args = parser.parse_args()

    # Resolve tokenizer
    tokenize_fn = None
    if args.lemmatize:
        if args.language != "uk":
            print("WARNING: --lemmatize is only supported with --language uk. Ignoring.")
        else:
            from uk_enhancements import make_lemmatizer
            tokenize_fn = make_lemmatizer()
            print("  Lemmatizer: pymorphy2 (Ukrainian)")

    print(f"Loading LongMemEval from {args.data_file}...")
    data = load_lme(args.data_file)
    print(f"  {len(data)} questions loaded")
    if args.language == "uk":
        print(f"  Language: Ukrainian | Lemmatize: {args.lemmatize}")

    embedder = None
    if args.mode in ("vector", "hybrid", "enhanced_hybrid"):
        if args.local_embed:
            from local_embedder import LocalEmbedder
            embedder = LocalEmbedder()
            print(f"  Using local all-MiniLM-L6-v2 (same model as MemPalace)")
        else:
            embedder = E5Embedder(args.embedder_url)
            if not embedder.health_check():
                if args.mode == "vector":
                    print("Embedder unavailable. Cannot run vector-only mode.", file=sys.stderr)
                    sys.exit(1)
                print("  Embedder unavailable. Falling back to BM25-only.")
                args.mode = "bm25"
                embedder = None

    print(f"Running: mode={args.mode}, top_k={args.top_k}, limit={args.limit or 'all'}...")
    t_start = time.time()
    results = run_benchmark(
        data, mode=args.mode, embedder=embedder,
        top_k=args.top_k, limit=args.limit, verbose=args.verbose,
        language=args.language, tokenize_fn=tokenize_fn,
    )
    elapsed = time.time() - t_start

    overall = aggregate_metrics(results)
    by_category = aggregate_by_category(results)

    mode_label = args.mode
    if args.language == "uk":
        mode_label += "_uk"
    if args.lemmatize:
        mode_label += "_lemma"

    report = {
        "system": "ayona",
        "mode": mode_label,
        "language": args.language,
        "lemmatized": args.lemmatize,
        "dataset": "LongMemEval",
        "total_questions": len(results),
        "top_k": args.top_k,
        "elapsed_seconds": round(elapsed, 1),
        "avg_latency_ms": round(elapsed / len(results) * 1000, 1) if results else 0,
        "metrics": overall,
        "by_category": by_category,
        "per_question": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Results ({args.mode})")
    print(f"{'='*60}")
    print(f"Questions: {len(results)} | Time: {elapsed:.1f}s ({report['avg_latency_ms']:.0f}ms/q)")
    for k, v in overall.items():
        print(f"  {k:>10s}: {v*100:.1f}%")
    print("\nPer category:")
    for cat, m in by_category.items():
        print(f"  {cat:>30s}: R@5={m['R@5']*100:.1f}%  MRR={m['MRR']:.3f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
