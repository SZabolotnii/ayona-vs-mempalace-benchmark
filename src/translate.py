#!/usr/bin/env python3
"""
Translate LongMemEval dataset subset to Ukrainian via GitHub Models API (gpt-4o-mini).

Strategy:
  - Translate first MAX_SESSION_CHARS of each session (enough for BM25 retrieval signal)
  - Batch BATCH_SIZE sessions per API call (reduces TTFT overhead)
  - 3 parallel workers via ThreadPoolExecutor (stays under 15 RPM per account)
  - Checkpoint after every question; --resume to continue after interruption

Usage:
  python src/translate.py data/longmemeval_s_cleaned.json --limit 50 --out data/longmemeval_uk_50q.json

Requirements:
  pip install openai
  GITHUB_TOKEN env var (or in ~/Projects/generative-ai-for-beginners/.env)
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai not installed. Run: pip install openai")
    sys.exit(1)

# ── Config ─────────────────────────────────────────────────────────────────────
MAX_SESSION_CHARS = 500   # first N chars per session — enough BM25 signal
BATCH_SIZE = 10           # sessions per API call
MAX_WORKERS = 3           # parallel calls (15 RPM limit / ~21s per call → ~8/min, safe)
MIN_CALL_GAP = 2.0        # seconds between any two request starts (conservative)
API_TIMEOUT = 60          # seconds per call

SEP = "\n---SEP---\n"

SYSTEM_PROMPT = (
    "Translate the following text segments from English to Ukrainian. "
    "Each segment is separated by ---SEP---. "
    "Output ONLY the translated segments, in the same order, separated by ---SEP---. "
    "No explanations, no extra text. Preserve line breaks within each segment."
)

# ── Token resolution ───────────────────────────────────────────────────────────
def _get_github_token() -> str:
    t = os.environ.get("GITHUB_TOKEN", "")
    if t:
        return t
    env_path = Path.home() / "Projects/generative-ai-for-beginners/.env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("GITHUB_TOKEN="):
                return line.split("=", 1)[1].strip()
    return ""


GITHUB_TOKEN = _get_github_token()
if not GITHUB_TOKEN:
    print("ERROR: GITHUB_TOKEN not set")
    sys.exit(1)

CLIENT = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=GITHUB_TOKEN,
    timeout=API_TIMEOUT,
    max_retries=2,
)

# ── Rate limiter ────────────────────────────────────────────────────────────────
_rate_lock = threading.Lock()
_last_call_time = 0.0


def _rate_limited_call(texts: list[str]) -> list[str]:
    """Translate a list of text snippets in one batched API call."""
    global _last_call_time
    combined = SEP.join(texts)
    with _rate_lock:
        now = time.time()
        wait = MIN_CALL_GAP - (now - _last_call_time)
        if wait > 0:
            time.sleep(wait)
        _last_call_time = time.time()

    try:
        resp = CLIENT.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": combined},
            ],
            temperature=0.1,
        )
        result = resp.choices[0].message.content or ""
        parts = result.split("---SEP---")
        # Pad if model merged items
        while len(parts) < len(texts):
            parts.append(texts[len(parts)])
        return [p.strip() for p in parts[: len(texts)]]
    except Exception as e:
        print(f"\n    WARNING: batch call failed ({e}), keeping originals")
        return texts


# ── Session translation ────────────────────────────────────────────────────────
def _session_text(session) -> str:
    if isinstance(session, list):
        parts = [f"[{t.get('role', '')}] {t.get('content', '')}" for t in session]
        return "\n".join(parts)[:MAX_SESSION_CHARS]
    return str(session)[:MAX_SESSION_CHARS]


def translate_sessions_parallel(sessions: list) -> list:
    """Translate all sessions using batched parallel calls."""
    texts = [_session_text(s) for s in sessions]

    # Build batches
    batches = [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    translated_texts = [""] * len(texts)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        future_to_range = {}
        for bi, batch in enumerate(batches):
            start = bi * BATCH_SIZE
            f = ex.submit(_rate_limited_call, batch)
            future_to_range[f] = (start, start + len(batch))

        for f in as_completed(future_to_range):
            start, end = future_to_range[f]
            results = f.result()
            for i, r in enumerate(results):
                if start + i < len(translated_texts):
                    translated_texts[start + i] = r

    # Reconstruct session objects — put translated text in turn[0]
    out = []
    for orig_session, trans_text in zip(sessions, translated_texts):
        if isinstance(orig_session, list):
            new_session = [dict(t) for t in orig_session]
            new_session[0]["content"] = trans_text
            for t in new_session[1:]:
                t["content"] = ""
            out.append(new_session)
        else:
            out.append(trans_text)
    return out


def translate_item(item: dict) -> dict:
    """Translate one LME question item."""
    result = dict(item)
    result["question"] = _rate_limited_call([item["question"]])[0]
    result["haystack_sessions"] = translate_sessions_parallel(item["haystack_sessions"])
    return result


# ── Checkpoint helpers ─────────────────────────────────────────────────────────
def load_checkpoint(partial_path: str) -> list:
    p = Path(partial_path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        print(f"Resuming from checkpoint: {len(data)} questions already translated")
        return data
    return []


def save_checkpoint(data: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Translate LongMemEval to Ukrainian via GitHub Models (gpt-4o-mini)"
    )
    parser.add_argument("data_file")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--out", default="data/longmemeval_uk_50q.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    print(f"Loading {args.data_file}...")
    with open(args.data_file, encoding="utf-8") as f:
        source = json.load(f)

    subset = source[: args.limit]
    print(f"  {len(subset)} questions | gpt-4o-mini via GitHub Models")
    print(f"  Batch: {BATCH_SIZE} sessions/call | Workers: {MAX_WORKERS} | Chars/session: {MAX_SESSION_CHARS}")

    partial_path = args.out.replace(".json", "_partial.json")
    done = []
    start_idx = 0
    if args.resume:
        done = load_checkpoint(partial_path)
        start_idx = len(done)

    total = len(subset)
    t0 = time.time()

    for qi in range(start_idx, total):
        item = subset[qi]
        qtype = item.get("question_type", "?")
        qid = item.get("question_id", qi)
        n_sessions = len(item.get("haystack_sessions", []))
        n_batches = -(-n_sessions // BATCH_SIZE)  # ceil

        print(
            f"[{qi+1}/{total}] {qid} | {qtype} | {n_sessions} sessions ({n_batches} API calls)",
            end="", flush=True,
        )
        ti = time.time()

        item_t = translate_item(item)
        done.append(item_t)

        elapsed_item = time.time() - ti
        print(f" ✓ {elapsed_item:.0f}s")

        save_checkpoint(done, partial_path)
        elapsed = time.time() - t0
        done_count = qi - start_idx + 1
        rate = elapsed / done_count
        remaining = rate * (total - qi - 1)
        print(f"  → {len(done)} done | {elapsed:.0f}s total | ~{remaining:.0f}s left")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(done, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone: {len(done)} questions in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"Saved: {out_path}")
    Path(partial_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
