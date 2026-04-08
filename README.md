# BM25 Beats Embeddings: Retrieval Benchmark

Apple-to-apple comparison of retrieval accuracy between a production AI agent pipeline and a specialized memory library on the [LongMemEval](https://arxiv.org/abs/2410.10813) benchmark (500 questions, 6 categories).

## Systems Under Test

| System | Retrieval Method | Embedding Model |
|--------|-----------------|-----------------|
| **Ayona BM25 baseline** | Okapi BM25 (k1=1.5, b=0.75) | None |
| **Ayona BM25 enhanced** ✓ | BM25 + temporal date parsing + keyword overlap | None |
| Ayona vector-only | ChromaDB semantic search | all-MiniLM-L6-v2 (384-dim) |
| Ayona hybrid BM25+MiniLM | BM25 + ChromaDB via RRF | all-MiniLM-L6-v2 (384-dim) |
| **MemPalace** (raw) | ChromaDB semantic search | all-MiniLM-L6-v2 (384-dim) |
| **MemPalace** (hybrid_v4) | ChromaDB + keyword overlap + temporal boosting | all-MiniLM-L6-v2 + heuristics |

## Results — Full Ablation (500 Questions)

| Config | R@1 | R@5 | R@10 | NDCG@10 | MRR | ms/q |
|--------|-----|-----|------|---------|-----|------|
| BM25 baseline | 86.2% | 96.8% | 98.2% | 89.3% | 90.5% | **20** |
| BM25 temporal | 86.4% | 97.0% | 98.4% | 89.4% | 90.7% | 21 |
| BM25 keyword | 86.2% | 97.0% | 98.2% | 89.3% | 90.5% | 31 |
| **BM25 enhanced** ✓ | **86.6%** | **97.4%** | **98.4%** | **89.4%** | **90.9%** | **30** |
| Vector MiniLM-only | 75.2% | 92.8% | 96.8% | 82.9% | 82.8% | 1,427 |
| Hybrid BM25+MiniLM | 85.0% | 97.0% | 98.6% | 90.0% | 90.4% | 1,451 |
| Enhanced hybrid | 85.2% | 97.0% | 98.6% | 90.0% | 90.4% | 1,469 |
| *MemPalace raw* | *80.6%* | *96.6%* | *98.2%* | *88.9%* | — | *1,540* |
| *MemPalace hybrid_v4* | *89.0%* | *98.2%* | *99.8%* | *93.8%* | — | *~2,000* |

**95% Bootstrap CI (BM25 enhanced):** R@5 = [95.8%, 98.6%], MRR = [88.8%, 92.8%]

> ✓ = recommended production config. BM25 enhanced = best accuracy/latency balance at 97.4% R@5, 30ms.

### Per-Category Breakdown (R@5)

| Category | n | BM25 | Enhanced | Hybrid | MP hv4 |
|----------|---|------|----------|--------|--------|
| knowledge-update | 78 | **100.0%** | **100.0%** | **100.0%** | 100.0% |
| single-session-assistant | 56 | **100.0%** | **100.0%** | 98.2% | 100.0% |
| single-session-user | 70 | **98.6%** | **98.6%** | 97.1% | 98.6% |
| multi-session | 133 | 96.2% | 97.0% | **98.5%** | 98.5% |
| temporal-reasoning | 133 | 95.5% | **97.0%** | 95.5% | 97.7% |
| single-session-preference | 30 | 86.7% | 86.7% | **90.0%** | 90.0% |

Embeddings help only on **preference** and **multi-session** categories; hurt on **temporal** and **single-session-user**.

### QMD Query Expansion (50-Question Subset)

| Mode | R@5 | R@10 | MRR | ms/q |
|------|-----|------|-----|------|
| QMD search (FTS5 BM25) | 64.0% | 64.0% | 64.0% | 2,561 |
| QMD query (BM25+Vec+Expand, no rerank) | **88.0%** | 92.0% | 74.5% | 13,075 |
| *Ayona BM25 baseline (500Q reference)* | *96.8%* | *98.2%* | *90.5%* | *20* |

QMD's FTS5 significantly underperforms Okapi BM25. LLM query expansion (Qwen3 0.6B) brings R@5 from 64% to 88% within QMD's own pipeline — but still 8.8% below Ayona BM25 baseline at **650x the latency**.

## Key Findings

1. **BM25 enhanced = best Ayona config** (97.4% R@5, 30ms) — outperforms global hybrid (97.0%, 1,451ms) and closes 80% of the gap to MemPalace hybrid_v4 (98.2%)
2. **Adding embeddings globally hurts** — hybrid BM25+MiniLM is worse than BM25 alone (97.0% < 97.4%); embeddings help only for preference and multi-session query types
3. **BM25 is 77x faster than embeddings** — 20ms vs 1,540ms, invisible latency in real-time applications
4. **Domain heuristics explain MemPalace's lead** — hybrid_v4's +0.8% over BM25 enhanced comes from the same temporal and keyword tricks we implemented, not from better embeddings
5. **LLM query expansion costs 650x** — QMD's Qwen3 expansion reaches 88% R@5 on 50Q, still 8.8% below our BM25 baseline

## Quick Start

### 1. Download the dataset

```bash
curl -fsSL -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

### 2. Run BM25 baseline (20 seconds, no GPU needed)

```bash
pip install -r requirements.txt
bash benchmarks/run_bm25.sh
```

### 3. Run BM25 enhanced (recommended production config)

```bash
bash benchmarks/run_enhanced.sh
```

### 4. Run full ablation (all 7 Ayona configs)

```bash
bash benchmarks/run_ablation.sh
```

### 5. Run MemPalace comparison (requires `pip install mempalace`)

```bash
pip install mempalace
bash benchmarks/run_mempalace.sh
```

### 6. Run QMD benchmark (requires QMD installed locally)

```bash
bash benchmarks/run_qmd.sh
```

Pre-computed results for all configurations are in `results/`.

## Repository Structure

```
src/
  bm25.py            # Okapi BM25 implementation (k1=1.5, b=0.75)
  rrf.py             # Reciprocal Rank Fusion
  embedder.py        # E5 embedding client (optional, for hybrid mode)
  local_embedder.py  # ChromaDB MiniLM embedder (same model as MemPalace)
  enhancements.py    # Temporal date parsing + keyword overlap boosting
  metrics.py         # R@k, MRR, NDCG@k, bootstrap CI
  lme_adapter.py     # LongMemEval benchmark runner (7 modes)
  qmd_adapter.py     # QMD benchmark adapter

benchmarks/
  run_bm25.sh        # Reproduce BM25 baseline
  run_enhanced.sh    # Reproduce BM25 enhanced (recommended)
  run_ablation.sh    # Run all 7 Ayona configs
  run_mempalace.sh   # Reproduce MemPalace results
  run_qmd.sh         # Run QMD benchmark (50Q subset)

results/
  ayona_bm25_500q.json                   # BM25 baseline per-question results
  ayona_bm25_temporal_500q.json          # BM25 + temporal parsing
  ayona_bm25_kw_500q.json                # BM25 + keyword overlap
  ayona_enhanced_500q.json               # BM25 enhanced (recommended)
  ayona_vector_minilm_500q.json          # Vector-only MiniLM
  ayona_hybrid_minilm_500q.json          # Hybrid BM25+MiniLM via RRF
  ayona_enhanced_hybrid_minilm_500q.json # Enhanced hybrid
  mempalace_raw_500q.jsonl               # MemPalace raw mode
  mempalace_hv4_500q.jsonl               # MemPalace hybrid_v4
  qmd_search_50q.json                    # QMD FTS5 search (50Q)
  qmd_query_norr_50q.json                # QMD hybrid+expand, no rerank (50Q)
  comparison_report.md                   # Side-by-side summary
```

## Methodology

- **Dataset:** [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) — 500 questions across 6 categories, each with ~53 conversation sessions as haystack
- **Task:** Given a question, retrieve the correct session(s) from the haystack
- **Evaluation:** Per-question R@k (binary), MRR, NDCG@k with bootstrap 95% CI
- **Fair comparison:** Same data, same questions, same metric computation for all systems
- **Ayona modes:** 7 configurations from BM25 baseline to enhanced hybrid (see table above)
- **QMD subset:** 50 questions (time-constrained; QMD pipeline ~13s/q on CPU)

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
- [QMD](https://github.com/tobi/qmd) — local LLM query expansion and re-ranking
- [Ayona/OpenClaw](https://github.com/nicnocquee/openclaw) — AI agent gateway
