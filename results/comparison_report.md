# Ayona vs MemPalace — LongMemEval Benchmark Comparison

**Date:** 2026-04-07
**Dataset:** LongMemEval (500 questions)
**Ayona mode:** BM25 (Ayona)
**MemPalace mode:** hybrid_v4 (MemPalace best zero-API)

## Overall Metrics

| Metric | Ayona | MemPalace | Delta |
|--------|-------|-----------|-------|
| R@1 | 86.2% | 89.0% | -2.8% |
| R@5 | 96.8% | 98.2% | -1.4% |
| R@10 | 98.2% | 99.8% | -1.6% |
| NDCG@10 | 89.3% | 93.8% | -4.5% |
| MRR | 90.5% | — | — |
| R@30 | — | 100.0% | — |
| R@50 | — | 100.0% | — |

## Bootstrap 95% Confidence Intervals (Ayona)

- **R@5:** 96.8% [95.2%, 98.2%]
- **MRR:** 90.5% [88.4%, 92.6%]

## Per-Category Breakdown

| Category | Ayona R@5 | MP R@5 | Delta | Ayona MRR |
|----------|-----------|--------|-------|-----------|
| knowledge-update | 100.0% | 100.0% | +0.0% | 97.1% |
| multi-session | 96.2% | 98.5% | -2.3% | 90.8% |
| single-session-assistant | 100.0% | 100.0% | +0.0% | 100.0% |
| single-session-preference | 86.7% | 90.0% | -3.3% | 56.6% |
| single-session-user | 98.6% | 98.6% | +0.0% | 93.7% |
| temporal-reasoning | 95.5% | 97.7% | -2.3% | 88.2% |

## Ayona Failure Analysis (R@5 misses)

Total misses: 16/500

| # | Type | Question (truncated) |
|---|------|---------------------|
| 1 | single-session-user | How much time do I dedicate to practicing violin every day? |
| 2 | multi-session | How many different doctors did I visit? |
| 3 | multi-session | How many times did I bake something in the past two weeks? |
| 4 | single-session-preference | Can you recommend some recent publications or conferences th... |
| 5 | single-session-preference | What should I serve for dinner this weekend with my homegrow... |
| 6 | single-session-preference | I've been having trouble with the battery life on my phone l... |
| 7 | single-session-preference | I've been feeling nostalgic lately. Do you think it would be... |
| 8 | multi-session | What is the total distance of the hikes I did on two consecu... |
| 9 | multi-session | How many years older am I than when I graduated from college... |
| 10 | multi-session | What is the total number of siblings I have? |
| 11 | temporal-reasoning | What is the order of the three sports events I participated ... |
| 12 | temporal-reasoning | I mentioned participating in a sports event two weeks ago. W... |
| 13 | temporal-reasoning | What was the the life event of one of my relatives that I pa... |
| 14 | temporal-reasoning | Who did I meet with during the lunch last Tuesday? |
| 15 | temporal-reasoning | What was the significant buisiness milestone I mentioned fou... |
| 16 | temporal-reasoning | What kitchen appliance did I buy 10 days ago? |
