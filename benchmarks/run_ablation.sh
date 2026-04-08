#!/usr/bin/env bash
# Run full Ayona ablation: all 7 configurations on LongMemEval 500Q
# Approximate total time: ~2 hours (vector/hybrid modes are ~25 min each)

set -euo pipefail

DATA="${1:-data/longmemeval_s_cleaned.json}"

if [ ! -f "$DATA" ]; then
  echo "Dataset not found: $DATA"
  echo "Download with:"
  echo "  curl -fsSL -o $DATA https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
  exit 1
fi

MODES=(
  "bm25:results/ayona_bm25_500q.json"
  "bm25_temporal:results/ayona_bm25_temporal_500q.json"
  "bm25_kw:results/ayona_bm25_kw_500q.json"
  "enhanced:results/ayona_enhanced_500q.json"
  "vector:results/ayona_vector_minilm_500q.json"
  "hybrid:results/ayona_hybrid_minilm_500q.json"
  "enhanced_hybrid:results/ayona_enhanced_hybrid_minilm_500q.json"
)

echo "Running full Ayona ablation (7 configurations)..."
echo ""

for entry in "${MODES[@]}"; do
  mode="${entry%%:*}"
  out="${entry##*:}"

  if [ -f "$out" ]; then
    echo "[$mode] already exists ($out), skipping."
    continue
  fi

  echo "[$mode] running → $out"
  python src/lme_adapter.py "$DATA" --mode "$mode" --top-k 10 --out "$out" -v
  echo ""
done

echo "All configurations done. Results in results/"
