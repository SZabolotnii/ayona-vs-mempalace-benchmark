#!/usr/bin/env bash
# Run Ukrainian BM25 benchmark — 4 configurations on LongMemEval-UK (50Q)
#
# Prerequisites:
#   1. Translated dataset:  data/longmemeval_uk_50q.json
#      Generate with: python src/translate.py data/longmemeval_s_cleaned.json --limit 50
#   2. pymorphy2 for lemmatized modes:
#      pip install pymorphy2 pymorphy2-dicts-uk
#
# Results:
#   results/ayona_bm25_uk_50q.json         — BM25 baseline (no lemma)
#   results/ayona_enhanced_uk_50q.json     — BM25 + UK temporal/stop words
#   results/ayona_bm25_uk_lemma_50q.json   — BM25 + pymorphy2 lemmatization
#   results/ayona_enhanced_uk_lemma_50q.json — Enhanced + lemmatization

set -euo pipefail

DATA="${1:-data/longmemeval_uk_50q_google.json}"

if [ ! -f "$DATA" ]; then
  echo "ERROR: Ukrainian dataset not found: $DATA"
  echo ""
  echo "Generate it first:"
  echo "  python src/translate.py data/longmemeval_s_cleaned.json --limit 50 --out $DATA"
  exit 1
fi

echo "=== Ukrainian BM25 Benchmark (4 configurations) ==="
echo "Dataset: $DATA"
echo ""

# 1. BM25 baseline (no lemmatization, no Ukrainian enhancements)
echo "[1/4] BM25 baseline (UK text, no lemma)"
python src/lme_adapter.py "$DATA" --mode bm25 --language uk \
    --out results/ayona_bm25_uk_50q_google.json -v

echo ""

# 2. BM25 enhanced (UK temporal patterns + UK stop words, no lemma)
echo "[2/4] BM25 enhanced (UK temporal + stop words, no lemma)"
python src/lme_adapter.py "$DATA" --mode enhanced --language uk \
    --out results/ayona_enhanced_uk_50q_google.json -v

echo ""

# 3. BM25 + pymorphy3 lemmatization (no enhancements)
echo "[3/4] BM25 baseline + pymorphy3 lemmatization"
python src/lme_adapter.py "$DATA" --mode bm25 --language uk --lemmatize \
    --out results/ayona_bm25_uk_lemma_50q_google.json -v

echo ""

# 4. BM25 enhanced + lemmatization (full Ukrainian stack)
echo "[4/4] BM25 enhanced + pymorphy3 lemmatization (full UK stack)"
python src/lme_adapter.py "$DATA" --mode enhanced --language uk --lemmatize \
    --out results/ayona_enhanced_uk_lemma_50q_google.json -v

echo ""
echo "=== Summary ==="
echo ""
echo "| Config                    | Lang | R@5  | ms/q |"
echo "|---------------------------|------|------|------|"
echo "| BM25 baseline (EN ref)    |  EN  | 96.8%|  20  |"
echo "| BM25 enhanced (EN ref)    |  EN  | 97.4%|  30  |"

for f in \
    results/ayona_bm25_uk_50q_google.json \
    results/ayona_enhanced_uk_50q_google.json \
    results/ayona_bm25_uk_lemma_50q_google.json \
    results/ayona_enhanced_uk_lemma_50q_google.json; do
  if [ -f "$f" ]; then
    label=$(basename "$f" .json | sed 's/ayona_//')
    python3 -c "
import json
d = json.load(open('$f'))
m = d['metrics']
print(f'| {\"$label\":<25} |  UK  | {m[\"R@5\"]*100:.1f}% | {d[\"avg_latency_ms\"]:.0f}ms |')
"
  fi
done

echo ""
echo "Done. Full results in results/"
