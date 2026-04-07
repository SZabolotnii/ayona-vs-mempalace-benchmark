#!/bin/bash
# Run MemPalace benchmarks on LongMemEval (requires: pip install mempalace)
set -euo pipefail

DATA="${1:-data/longmemeval_s_cleaned.json}"
MEMPALACE_REPO="${MEMPALACE_REPO:-/tmp/mempalace-repo}"

if [ ! -f "$DATA" ]; then
    echo "Dataset not found: $DATA"
    exit 1
fi

if [ ! -d "$MEMPALACE_REPO/benchmarks" ]; then
    echo "Cloning MemPalace repo..."
    git clone --depth 1 https://github.com/milla-jovovich/mempalace "$MEMPALACE_REPO"
fi

echo "=== MemPalace raw mode ==="
python "$MEMPALACE_REPO/benchmarks/longmemeval_bench.py" "$DATA" \
    --mode raw --out results/mempalace_raw_500q.jsonl

echo ""
echo "=== MemPalace hybrid_v4 mode ==="
python "$MEMPALACE_REPO/benchmarks/longmemeval_bench.py" "$DATA" \
    --mode hybrid_v4 --out results/mempalace_hv4_500q.jsonl
