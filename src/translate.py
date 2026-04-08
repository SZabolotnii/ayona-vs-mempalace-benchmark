#!/usr/bin/env python3
"""
Translate LongMemEval dataset subset to Ukrainian using Claude API.

Preserves JSON structure (IDs, dates, categories) — only text content is translated.
Saves progress every 10 questions to allow resuming after interruption.

Usage:
  python src/translate.py data/longmemeval_s_cleaned.json \\
      --limit 50 --out data/longmemeval_uk_50q.json

Requirements:
  pip install anthropic
  export ANTHROPIC_API_KEY=sk-ant-...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    import anthropic
except ImportError:
    print("ERROR: anthropic package not installed. Run: pip install anthropic")
    sys.exit(1)


MODEL = "claude-haiku-4-5-20251001"
BATCH_SESSIONS = 5          # sessions per API call (balance: cost vs # calls)
CHECKPOINT_EVERY = 10       # save partial results every N questions
MAX_RETRIES = 3
RETRY_DELAY = 5.0           # seconds between retries


def translate_text(client: anthropic.Anthropic, text: str) -> str:
    """Translate a single text block to Ukrainian."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                messages=[{
                    "role": "user",
                    "content": (
                        "Translate the following text to Ukrainian. "
                        "Preserve all formatting, punctuation, names, and technical terms. "
                        "Return ONLY the translation, no commentary:\n\n"
                        f"{text}"
                    ),
                }],
            )
            return response.content[0].text.strip()
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    Retry {attempt + 1}/{MAX_RETRIES}: {e}")
                time.sleep(RETRY_DELAY)
            else:
                print(f"    FAILED after {MAX_RETRIES} attempts: {e}")
                return text  # Return original on failure


def translate_sessions_batch(
    client: anthropic.Anthropic,
    sessions: list[list[dict]],
) -> list[list[dict]]:
    """Translate a batch of sessions (list of turn lists) in one API call."""
    # Serialize to numbered JSON for the model
    payload = json.dumps(
        [
            [{"role": t.get("role", ""), "content": t.get("content", "")} for t in s]
            for s in sessions
        ],
        ensure_ascii=False,
    )

    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=8192,
                messages=[{
                    "role": "user",
                    "content": (
                        "Translate the following JSON array of conversation sessions to Ukrainian. "
                        "Each session is a list of turns with 'role' and 'content' fields. "
                        "Translate ONLY the 'content' values. Keep 'role' values unchanged. "
                        "Preserve names, technical terms, dates, and numbers. "
                        "Return ONLY valid JSON with the same structure, no commentary:\n\n"
                        f"{payload}"
                    ),
                }],
            )
            raw = response.content[0].text.strip()
            # Strip markdown code block if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            translated = json.loads(raw)
            return translated
        except json.JSONDecodeError as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    JSON parse error, retry {attempt + 1}: {e}")
                time.sleep(RETRY_DELAY)
            else:
                print(f"    JSON parse failed — returning originals")
                return sessions
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    Retry {attempt + 1}/{MAX_RETRIES}: {e}")
                time.sleep(RETRY_DELAY)
            else:
                print(f"    FAILED — returning originals")
                return sessions

    return sessions


def translate_item(client: anthropic.Anthropic, item: dict) -> dict:
    """Translate one LME question item (question + all haystack sessions)."""
    result = dict(item)  # shallow copy — IDs, dates, types stay as-is

    # Translate the question
    result["question"] = translate_text(client, item["question"])

    # Translate haystack sessions in batches of BATCH_SESSIONS
    sessions = item["haystack_sessions"]
    translated_sessions = []
    for i in range(0, len(sessions), BATCH_SESSIONS):
        batch = sessions[i : i + BATCH_SESSIONS]
        translated_batch = translate_sessions_batch(client, batch)
        translated_sessions.extend(translated_batch)

    result["haystack_sessions"] = translated_sessions
    return result


def load_checkpoint(partial_path: str) -> list[dict]:
    """Load partial progress if checkpoint file exists."""
    p = Path(partial_path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        print(f"Resuming from checkpoint: {len(data)} questions already translated")
        return data
    return []


def save_checkpoint(data: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Translate LongMemEval dataset to Ukrainian via Claude API"
    )
    parser.add_argument("data_file", help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--limit", type=int, default=50, help="Number of questions to translate")
    parser.add_argument("--out", default="data/longmemeval_uk_50q.json")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint if exists")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    print(f"Loading dataset from {args.data_file}...")
    with open(args.data_file, encoding="utf-8") as f:
        source = json.load(f)

    subset = source[: args.limit]
    print(f"  Selected {len(subset)} questions for translation")

    # Checkpoint path
    partial_path = args.out.replace(".json", "_partial.json")

    # Resume support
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
        n_batches = (n_sessions + BATCH_SESSIONS - 1) // BATCH_SESSIONS

        print(
            f"[{qi + 1}/{total}] {qid} | {qtype} | "
            f"{n_sessions} sessions ({n_batches} batches)"
        )

        item_t = translate_item(client, item)
        done.append(item_t)

        # Checkpoint
        if (qi + 1) % CHECKPOINT_EVERY == 0 or (qi + 1) == total:
            save_checkpoint(done, partial_path)
            elapsed = time.time() - t0
            rate = elapsed / (qi - start_idx + 1)
            remaining = rate * (total - qi - 1)
            print(
                f"  Checkpoint saved ({len(done)} done). "
                f"Elapsed: {elapsed:.0f}s, ~{remaining:.0f}s remaining"
            )

    # Write final output
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(done, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone: {len(done)} questions translated in {elapsed:.0f}s")
    print(f"Saved: {out_path}")

    # Cleanup checkpoint
    Path(partial_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
