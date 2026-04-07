# Data

The LongMemEval dataset is not included in this repository due to size.

## Download

```bash
curl -fsSL -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

**Size:** ~265 MB
**Format:** JSON array of 500 items, each with:
- `question` — the query
- `question_type` — one of 6 categories
- `answer_session_ids` — ground truth session IDs
- `haystack_sessions` — list of ~53 conversation sessions (each a list of turns)
- `haystack_session_ids` — parallel session ID list
- `haystack_dates` — timestamps

## Source

- **Paper:** [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813)
- **Dataset:** [xiaowu0162/longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
