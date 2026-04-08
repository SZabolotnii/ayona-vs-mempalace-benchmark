#!/usr/bin/env bash
# Run Ayona BM25 enhanced benchmark (recommended production config)
# Enhanced = BM25 + temporal date parsing + keyword overlap boosting
# Results: R@5=97.4%, 30ms/q on LongMemEval 500Q

set -euo pipefail

DATA="${1:-data/longmemeval_s_cleaned.json}"
OUT="${2:-results/ayona_enhanced_500q.json}"

if [ ! -f "$DATA" ]; then
  echo "Dataset not found: $DATA"
  echo "Download with:"
  echo "  curl -fsSL -o $DATA https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
  exit 1
fi

echo "Running Ayona BM25 enhanced benchmark..."
echo "  mode: enhanced (BM25 + temporal + keyword)"
echo "  input: $DATA"
echo "  output: $OUT"
echo ""

python src/lme_adapter.py "$DATA" --mode enhanced --top-k 10 --out "$OUT" -v

echo ""
echo "Done. Results saved to $OUT"
