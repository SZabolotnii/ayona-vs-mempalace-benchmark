#!/usr/bin/env bash
# Run QMD benchmark on 50-question subset
# Requires: qmd installed and available in PATH (https://github.com/tobi/qmd)
# Requires: Qwen3 0.6B GGUF model pulled locally
#
# Results (pre-computed):
#   QMD search (FTS5):              R@5=64.0%, 2,561ms/q
#   QMD query (hybrid+expand):      R@5=88.0%, 13,075ms/q
#   Reference — Ayona BM25 (500Q): R@5=96.8%,    20ms/q

set -euo pipefail

DATA="${1:-data/longmemeval_s_cleaned.json}"
LIMIT="${2:-50}"

if ! command -v qmd &> /dev/null; then
  echo "qmd not found in PATH."
  echo "Install from: https://github.com/tobi/qmd"
  echo ""
  echo "Pre-computed results available in:"
  echo "  results/qmd_search_50q.json"
  echo "  results/qmd_query_norr_50q.json"
  exit 1
fi

if [ ! -f "$DATA" ]; then
  echo "Dataset not found: $DATA"
  exit 1
fi

echo "Running QMD benchmark on $LIMIT questions..."
echo "  search mode (FTS5 BM25) → results/qmd_search_50q.json"
python src/qmd_adapter.py "$DATA" --mode search --limit "$LIMIT" --out results/qmd_search_50q.json -v

echo ""
echo "  query mode (hybrid+expand, no rerank) → results/qmd_query_norr_50q.json"
python src/qmd_adapter.py "$DATA" --mode query --no-rerank --limit "$LIMIT" --out results/qmd_query_norr_50q.json -v

echo ""
echo "Done. Warning: QMD query mode runs at ~13,000ms/q on CPU (650x overhead vs BM25)."
