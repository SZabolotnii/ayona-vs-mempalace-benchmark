#!/bin/bash
# Run Ayona BM25 benchmark on LongMemEval (no embedder needed)
set -euo pipefail

DATA="${1:-data/longmemeval_s_cleaned.json}"
OUT="${2:-results/ayona_bm25_500q.json}"

if [ ! -f "$DATA" ]; then
    echo "Dataset not found: $DATA"
    echo "Download it first: curl -fsSL -o data/longmemeval_s_cleaned.json \\"
    echo "  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
    exit 1
fi

cd "$(dirname "$0")/.."
python src/lme_adapter.py "$DATA" --mode bm25 --top-k 10 --out "$OUT" -v
