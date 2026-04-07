#!/usr/bin/env python3
"""
LongMemEval benchmark adapter for QMD (Query Markdown).

Creates temporary markdown files from LongMemEval sessions,
indexes them with QMD, queries, and evaluates against ground truth.

QMD provides:
- BM25 (FTS5) + Vector Search (GGUF) + LLM Re-ranking (Qwen3 0.6B)
- Query Expansion (LLM-based)
- Three modes: search (BM25 only), vsearch (vector only), query (hybrid)

Usage:
  python src/qmd_adapter.py data/longmemeval_s_cleaned.json --mode search --limit 50
  python src/qmd_adapter.py data/longmemeval_s_cleaned.json --mode query --limit 50
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import aggregate_by_category, aggregate_metrics, recall_at_k, mrr

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "i", "me", "my",
    "you", "your", "we", "our", "they", "them", "their", "he", "she",
    "it", "its", "this", "that", "these", "those", "what", "which",
    "who", "whom", "when", "where", "how", "why", "not", "no", "and",
    "or", "but", "if", "of", "in", "to", "for", "with", "on", "at",
    "by", "from", "about", "as", "into", "through", "during", "before",
    "after", "above", "below", "between", "under", "again", "further",
    "then", "once", "here", "there", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "just",
}


def extract_keywords(query: str) -> str:
    """Extract content keywords from natural language query (strip stop words)."""
    words = re.findall(r'\w+', query.lower())
    keywords = [w for w in words if w not in STOP_WORDS and len(w) > 1]
    return " ".join(keywords)

# Find QMD binary
NPM_ROOT = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
QMD_BIN = os.path.join(NPM_ROOT, "@tobilu/qmd/bin/qmd")
if not os.path.exists(QMD_BIN):
    QMD_BIN = shutil.which("qmd") or "qmd"


def build_session_files(item: dict, tmpdir: str) -> Tuple[List[str], List[str]]:
    """Write each session as a markdown file. Returns (file_paths, session_ids)."""
    session_ids = item["haystack_session_ids"]
    paths = []
    for i, (sid, session) in enumerate(zip(session_ids, item["haystack_sessions"])):
        fname = f"{sid}.md"
        fpath = os.path.join(tmpdir, fname)
        if isinstance(session, list):
            text = "\n\n".join(
                f"**{t.get('role', 'unknown')}:** {t.get('content', '')}"
                for t in session
            )
        elif isinstance(session, str):
            text = session
        else:
            text = str(session)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(f"# Session {sid}\n\n{text}\n")
        paths.append(fpath)
    return paths, session_ids


def qmd_index(tmpdir: str, index_name: str = "lme_bench") -> str:
    """Index a directory with QMD. Returns collection name."""
    # Add collection (QMD auto-names from dirname)
    result = subprocess.run(
        [QMD_BIN, "collection", "add", tmpdir, "--index", index_name],
        capture_output=True, text=True, timeout=60,
    )
    # Extract collection name from dirname
    coll_name = os.path.basename(tmpdir)
    return coll_name


def qmd_embed(index_name: str = "lme_bench") -> bool:
    """Generate embeddings for QMD index."""
    result = subprocess.run(
        [QMD_BIN, "embed", "--index", index_name],
        capture_output=True, text=True, timeout=300,
    )
    return result.returncode == 0


def qmd_search(query: str, mode: str, index_name: str, coll_name: str, top_k: int = 10, no_rerank: bool = False) -> List[dict]:
    """Run QMD search and parse JSON results."""
    cmd = [QMD_BIN, mode, query, "--json", "-n", str(top_k),
           "--index", index_name, "-c", coll_name]
    if no_rerank and mode == "query":
        cmd.append("--no-rerank")

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=300,
    )
    if result.returncode != 0:
        return []

    try:
        data = json.loads(result.stdout)
        if isinstance(data, list):
            return data
        return data.get("results", data.get("hits", []))
    except json.JSONDecodeError:
        return []


def qmd_cleanup(coll_name: str, index_name: str):
    """Remove QMD collection."""
    subprocess.run(
        [QMD_BIN, "collection", "remove", coll_name, "--index", index_name],
        capture_output=True, text=True, timeout=10,
    )


def extract_session_id_from_result(result: dict, id_map: dict) -> str:
    """Extract session ID from QMD result using reverse mapping.

    QMD normalizes filenames (underscores → hyphens, lowercase),
    so we need a map from normalized names back to original session IDs.
    """
    path = result.get("file", result.get("path", result.get("document", "")))
    basename = os.path.basename(path).replace(".md", "")
    return id_map.get(basename, basename)


def build_filename_map(session_ids: List[str]) -> dict:
    """Map QMD-normalized filenames back to original session IDs.

    QMD transforms: 'answer_280352e9' → 'answer-280352e9' (underscores → hyphens, lowercase)
    """
    mapping = {}
    for sid in session_ids:
        # QMD normalization: lowercase + replace _ with -
        normalized = sid.lower().replace("_", "-")
        mapping[normalized] = sid
    return mapping


def run_benchmark(
    data: list,
    mode: str = "search",
    top_k: int = 10,
    limit: int = 0,
    verbose: bool = False,
    no_rerank: bool = False,
) -> list:
    if limit > 0:
        data = data[:limit]

    results = []
    total = len(data)
    t0 = time.time()

    for qi, item in enumerate(data):
        question = item["question"]
        question_type = item["question_type"]
        relevant_ids = item["answer_session_ids"]

        with tempfile.TemporaryDirectory(prefix="qmd_lme_") as tmpdir:
            # Write session files
            _, session_ids = build_session_files(item, tmpdir)

            # Index
            index_name = f"lme_q{qi}"
            coll_name = qmd_index(tmpdir, index_name)

            # Embed (only for vector/query modes)
            if mode in ("vsearch", "query"):
                qmd_embed(index_name)

            # Build reverse filename map
            id_map = build_filename_map(session_ids)

            # Search (use keywords for BM25 mode, full question for hybrid/vector)
            search_query = extract_keywords(question) if mode == "search" else question
            hits = qmd_search(search_query, mode, index_name, coll_name, top_k, no_rerank)

            # Extract session IDs from results using reverse map
            retrieved_ids = [extract_session_id_from_result(h, id_map) for h in hits]

            # Cleanup
            qmd_cleanup(coll_name, index_name)

        result = {
            "question_id": item.get("question_id", qi),
            "question": question,
            "question_type": question_type,
            "relevant_ids": relevant_ids,
            "retrieved_ids": retrieved_ids,
            "hit_at_1": recall_at_k(retrieved_ids, relevant_ids, 1) > 0,
            "hit_at_5": recall_at_k(retrieved_ids, relevant_ids, 5) > 0,
            "hit_at_10": recall_at_k(retrieved_ids, relevant_ids, 10) > 0,
            "mrr": mrr(retrieved_ids, relevant_ids),
        }
        results.append(result)

        if verbose and (qi + 1) % 10 == 0:
            elapsed = time.time() - t0
            r5 = sum(1 for r in results if r["hit_at_5"]) / len(results)
            print(f"  [{qi+1}/{total}] R@5={r5:.3f} ({elapsed:.1f}s)")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="LongMemEval benchmark — QMD hybrid retrieval"
    )
    parser.add_argument("data_file", help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--mode", choices=["search", "vsearch", "query"], default="search",
                        help="search=BM25, vsearch=vector, query=hybrid+expansion+rerank")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-rerank", action="store_true", help="Skip LLM reranking (query mode only)")
    parser.add_argument("--out", default="results/qmd_search_500q.json")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    print(f"Loading LongMemEval from {args.data_file}...")
    with open(args.data_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data)} questions loaded")
    print(f"  QMD binary: {QMD_BIN}")
    print(f"  Mode: {mode_desc(args.mode, args.no_rerank)}")

    t_start = time.time()
    results = run_benchmark(
        data, mode=args.mode, top_k=args.top_k,
        limit=args.limit, verbose=args.verbose, no_rerank=args.no_rerank,
    )
    elapsed = time.time() - t_start

    overall = aggregate_metrics(results)
    by_category = aggregate_by_category(results)

    report = {
        "system": "qmd",
        "mode": mode_desc(args.mode, args.no_rerank),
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
    print(f"QMD LongMemEval Benchmark ({mode_desc(args.mode, args.no_rerank)})")
    print(f"{'='*60}")
    print(f"Questions: {len(results)} | Time: {elapsed:.1f}s ({report['avg_latency_ms']:.0f}ms/q)")
    for k, v in overall.items():
        print(f"  {k:>10s}: {v*100:.1f}%")
    print("\nPer category:")
    for cat, m in by_category.items():
        print(f"  {cat:>30s}: R@5={m['R@5']*100:.1f}%  MRR={m['MRR']:.3f}")
    print(f"\nSaved: {out_path}")


def mode_desc(mode: str, no_rerank: bool) -> str:
    labels = {"search": "BM25 (FTS5)", "vsearch": "Vector (GGUF)", "query": "Hybrid (BM25+Vec+Rerank+Expand)"}
    desc = labels.get(mode, mode)
    if no_rerank and mode == "query":
        desc = "Hybrid (BM25+Vec+Expand, no rerank)"
    return desc


if __name__ == "__main__":
    main()
