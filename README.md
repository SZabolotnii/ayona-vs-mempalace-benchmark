# BM25 Beats Embeddings: Retrieval Benchmark

Apple-to-apple comparison of retrieval accuracy between a production AI agent pipeline and a specialized memory library on the [LongMemEval](https://arxiv.org/abs/2410.10813) benchmark (500 questions, 6 categories).

## Systems Under Test

| System | Retrieval Method | Embedding Model |
|--------|-----------------|-----------------|
| **Ayona** (BM25) | Okapi BM25 (k1=1.5, b=0.75) | None |
| **MemPalace** (raw) | ChromaDB semantic search | all-MiniLM-L6-v2 (384-dim) |
| **MemPalace** (hybrid_v4) | ChromaDB + keyword overlap + temporal boosting | all-MiniLM-L6-v2 + heuristics |

## Results

| Metric | Ayona BM25 | MemPalace raw | MemPalace hybrid_v4 |
|--------|-----------|---------------|---------------------|
| **R@1** | 86.2% | 80.6% | **89.0%** |
| **R@5** | 96.8% | 96.6% | **98.2%** |
| **R@10** | 98.2% | 98.2% | **99.8%** |
| **NDCG@10** | 89.3% | 88.9% | **93.8%** |
| **Latency** | **20 ms/q** | 1,540 ms/q | ~2,000 ms/q |

### Per-Category Breakdown (R@5)

| Category | n | Ayona BM25 | MP raw | MP hybrid_v4 |
|----------|---|-----------|--------|--------------|
| knowledge-update | 78 | **100.0%** | 100.0% | 100.0% |
| single-session-assistant | 56 | **100.0%** | 96.4% | 100.0% |
| single-session-user | 70 | **98.6%** | 91.4% | 98.6% |
| multi-session | 133 | 96.2% | **99.2%** | 98.5% |
| temporal-reasoning | 133 | 95.5% | 94.7% | **97.7%** |
| single-session-preference | 30 | 86.7% | **96.7%** | 90.0% |

### Key Findings

1. **BM25-only matches embedding-based retrieval** on conversation memory tasks (R@5: 96.8% vs 96.6%)
2. **BM25 is 77x faster** (20ms vs 1,540ms per query) — no GPU or embedding model needed
3. **MemPalace hybrid_v4 leads by 1.4% R@5** thanks to keyword overlap boosting + temporal date parsing
4. **BM25 weaknesses**: preference queries (86.7%) and temporal reasoning (95.5%) — where semantic similarity helps

## Quick Start

### 1. Download the dataset

```bash
curl -fsSL -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

### 2. Run BM25 benchmark (no dependencies beyond numpy)

```bash
pip install -r requirements.txt
bash benchmarks/run_bm25.sh
```

### 3. Run MemPalace benchmark (requires `pip install mempalace`)

```bash
pip install mempalace
bash benchmarks/run_mempalace.sh
```

Pre-computed results for all three configurations are in `results/`.

## Repository Structure

```
src/
  bm25.py          # Okapi BM25 implementation (50 lines)
  rrf.py           # Reciprocal Rank Fusion (15 lines)
  embedder.py      # E5 embedding client (optional, for hybrid mode)
  metrics.py       # R@k, MRR, NDCG@k, bootstrap CI
  lme_adapter.py   # LongMemEval benchmark runner

benchmarks/
  run_bm25.sh      # Reproduce Ayona BM25 results
  run_mempalace.sh # Reproduce MemPalace results

results/
  ayona_bm25_500q.json       # Per-question Ayona results
  mempalace_raw_500q.jsonl   # Per-question MemPalace raw results
  mempalace_hv4_500q.jsonl   # Per-question MemPalace hybrid_v4 results
  comparison_report.md       # Side-by-side comparison
```

## Methodology

- **Dataset:** [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) — 500 questions across 6 categories, each with ~53 conversation sessions as haystack
- **Task:** Given a question, retrieve the correct session(s) from the haystack
- **Evaluation:** Per-question R@k (binary), MRR, NDCG@k with bootstrap 95% CI
- **Fair comparison:** Same data, same questions, same metric computation for all systems

## Context

This benchmark is part of the [Ayona/OpenClaw Architecture](https://medium.com/@szabolotnii) series:

- Part 1: "The Model Won't Save You" — 7 architectural layers
- Part 2: "Trust Is a Pipeline" — hybrid retrieval, scoped access
- Part 3: "From Single Agent to Composition" — multi-agent governance
- **Part 4: "BM25 Beats Embeddings"** — this benchmark

## License

MIT

## Acknowledgments

- [MemPalace](https://github.com/milla-jovovich/mempalace) — memory library with excellent benchmarking infrastructure
- [LongMemEval](https://arxiv.org/abs/2410.10813) — Wu et al., 2024
- [Ayona/OpenClaw](https://github.com/nicnocquee/openclaw) — AI agent gateway
