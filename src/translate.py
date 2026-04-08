#!/usr/bin/env python3
"""
Translate LongMemEval dataset to Ukrainian.

Providers:
  google    — deep-translator GoogleTranslator (free, full sessions, ~30 min/50Q)
  lmstudio  — Gemma 3n E4B MLX via LM Studio (local GPU)
  github    — gpt-4o-mini via GitHub Models (150 req/day limit)

Usage:
  python src/translate.py data/longmemeval_s_cleaned.json \\
      --limit 50 --out data/longmemeval_uk_50q.json --provider google

Requirements:
  pip install openai deep-translator
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from deep_translator import GoogleTranslator
    _GOOGLE_OK = True
except ImportError:
    _GOOGLE_OK = False

# ── Provider config ────────────────────────────────────────────────────────────
PROVIDERS = {
    "lmstudio": {
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key": "lm-studio",
        "model": "google/gemma-3n-e4b",
        "max_tokens": 600,
        "max_session_chars": 200,   # short enough to avoid OOM crashes
        "rate_delay": 0.2,          # small pause between calls for stability
        "timeout": 60,
        "max_retries": 1,
    },
    "github": {
        "max_session_chars": 3000,  # gpt-4o-mini handles larger context
        "base_url": "https://models.inference.ai.azure.com",
        "api_key": (
            os.environ.get("GITHUB_TOKEN") or
            next(
                (l.split("=", 1)[1].strip()
                 for l in open(str(Path.home() / "Projects/generative-ai-for-beginners/.env")).read().splitlines()
                 if l.startswith("GITHUB_TOKEN=")),
                "",
            )
            if (Path.home() / "Projects/generative-ai-for-beginners/.env").exists()
            else ""
        ),
        "model": "gpt-4o-mini",
        "max_tokens": 600,
        "rate_delay": 2.0,
        "timeout": 60,
        "max_retries": 2,
    },
}

SYSTEM_PROMPT = (
    "Перекладай англійський текст на українську мову. "
    "Виводь ТІЛЬКИ переклад без пояснень, коментарів та зайвого тексту. "
    "Зберігай форматування і переноси рядків оригіналу."
)

CHECKPOINT_EVERY = 1   # save after every question

_last_call = 0.0


def make_client(provider_cfg: dict) -> OpenAI:
    return OpenAI(
        base_url=provider_cfg["base_url"],
        api_key=provider_cfg["api_key"],
        timeout=provider_cfg["timeout"],
        max_retries=provider_cfg["max_retries"],
    )


def translate_text(client: OpenAI, cfg: dict, text: str) -> str:
    """Translate a single text block. Returns original on failure."""
    global _last_call
    if not text.strip():
        return text

    if cfg["rate_delay"] > 0:
        wait = cfg["rate_delay"] - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)

    try:
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.1,
            max_tokens=cfg["max_tokens"],
        )
        _last_call = time.time()
        return resp.choices[0].message.content.strip() or text
    except Exception as e:
        _last_call = time.time()
        print(f"\n    WARNING: translation failed ({type(e).__name__}: {e}), keeping original")
        return text


def session_to_text(session: list) -> str:
    """Concatenate turns into one document string."""
    return "\n".join(f"[{t.get('role', '')}] {t.get('content', '')}" for t in session)


def translate_item(client: OpenAI, cfg: dict, item: dict) -> dict:
    """Translate one LME question item."""
    result = dict(item)
    result["question"] = translate_text(client, cfg, item["question"])

    translated_sessions = []
    max_chars = cfg.get("max_session_chars", 0)
    for session in item["haystack_sessions"]:
        if isinstance(session, list):
            full_text = session_to_text(session)
            if max_chars:
                full_text = full_text[:max_chars]
            translated = translate_text(client, cfg, full_text)
            # Store as single-turn session (BM25 concatenates anyway)
            new_session = [dict(t) for t in session]
            new_session[0]["content"] = translated
            for t in new_session[1:]:
                t["content"] = ""
            translated_sessions.append(new_session)
        else:
            translated_sessions.append(translate_text(client, cfg, str(session)))

    result["haystack_sessions"] = translated_sessions
    return result


def load_checkpoint(path: str) -> list:
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        print(f"Resuming: {len(data)} questions already done")
        return data
    return []


def save_checkpoint(data: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def translate_text_google(text: str, rate_delay: float = 0.3) -> str:
    """Translate text using deep-translator GoogleTranslator. Returns original on failure."""
    global _last_call
    if not text.strip():
        return text
    if rate_delay > 0:
        wait = rate_delay - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
    try:
        # Google Translate has ~5000 char limit per call
        MAX_CHUNK = 4500
        if len(text) <= MAX_CHUNK:
            result = GoogleTranslator(source="en", target="uk").translate(text)
            _last_call = time.time()
            return result or text
        # Split into chunks on paragraph boundaries
        chunks = []
        current = []
        current_len = 0
        for line in text.split("\n"):
            if current_len + len(line) + 1 > MAX_CHUNK and current:
                chunks.append("\n".join(current))
                current = [line]
                current_len = len(line)
            else:
                current.append(line)
                current_len += len(line) + 1
        if current:
            chunks.append("\n".join(current))
        translated_chunks = []
        for chunk in chunks:
            r = GoogleTranslator(source="en", target="uk").translate(chunk)
            translated_chunks.append(r or chunk)
            time.sleep(0.1)
        _last_call = time.time()
        return "\n".join(translated_chunks)
    except Exception as e:
        _last_call = time.time()
        print(f"\n    WARNING: Google translation failed ({type(e).__name__}: {e}), keeping original")
        return text


def translate_item_google(item: dict, rate_delay: float = 0.3) -> dict:
    """Translate one LME item using Google Translate (full sessions, no truncation)."""
    result = dict(item)
    result["question"] = translate_text_google(item["question"], rate_delay)

    translated_sessions = []
    for session in item["haystack_sessions"]:
        if isinstance(session, list):
            full_text = session_to_text(session)
            translated = translate_text_google(full_text, rate_delay)
            new_session = [dict(t) for t in session]
            new_session[0]["content"] = translated
            for t in new_session[1:]:
                t["content"] = ""
            translated_sessions.append(new_session)
        else:
            translated_sessions.append(translate_text_google(str(session), rate_delay))

    result["haystack_sessions"] = translated_sessions
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Translate LongMemEval to Ukrainian (Google / LM Studio / GitHub Models)"
    )
    parser.add_argument("data_file")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--out", default="data/longmemeval_uk_50q.json")
    parser.add_argument("--provider", choices=["lmstudio", "github", "google"], default="lmstudio")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # ── Google provider (no OpenAI client needed) ──────────────────────────────
    if args.provider == "google":
        if not _GOOGLE_OK:
            print("ERROR: pip install deep-translator")
            sys.exit(1)
        print("Provider: google (deep-translator GoogleTranslator) | Free, full sessions ✓")

        print(f"Loading {args.data_file}...")
        with open(args.data_file, encoding="utf-8") as f:
            source = json.load(f)

        subset = source[: args.limit]
        print(f"  {len(subset)} questions | full session text (no truncation)")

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
            qid = item.get("question_id", qi)
            qtype = item.get("question_type", "?")
            n_sess = len(item.get("haystack_sessions", []))

            print(f"[{qi+1}/{total}] {qid} | {qtype} | {n_sess} sess", end="", flush=True)
            ti = time.time()

            item_t = translate_item_google(item)
            done.append(item_t)

            item_elapsed = time.time() - ti
            print(f" ✓ {item_elapsed:.0f}s")

            if (qi + 1) % CHECKPOINT_EVERY == 0 or (qi + 1) == total:
                save_checkpoint(done, partial_path)
                elapsed = time.time() - t0
                done_count = qi - start_idx + 1
                remaining = (elapsed / done_count) * (total - qi - 1)
                print(f"  → {len(done)}/{total} | {elapsed:.0f}s elapsed | ~{remaining:.0f}s left (~{remaining/60:.0f}min)")

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(done, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - t0
        print(f"\nDone: {len(done)} questions in {elapsed:.0f}s ({elapsed/60:.1f}min)")
        print(f"Saved: {out_path}")
        Path(partial_path).unlink(missing_ok=True)
        return

    # ── OpenAI-compatible providers (lmstudio / github) ───────────────────────
    if OpenAI is None:
        print("ERROR: pip install openai")
        sys.exit(1)

    cfg = PROVIDERS[args.provider]
    client = make_client(cfg)

    # Verify connection
    try:
        models = client.models.list()
        print(f"Provider: {args.provider} | Model: {cfg['model']} | Connected ✓")
    except Exception as e:
        print(f"ERROR: Cannot connect to {cfg['base_url']} — {e}")
        sys.exit(1)

    print(f"Loading {args.data_file}...")
    with open(args.data_file, encoding="utf-8") as f:
        source = json.load(f)

    subset = source[: args.limit]
    print(f"  {len(subset)} questions | full session text (no truncation)")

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
        qid = item.get("question_id", qi)
        qtype = item.get("question_type", "?")
        n_sess = len(item.get("haystack_sessions", []))

        print(f"[{qi+1}/{total}] {qid} | {qtype} | {n_sess} sess", end="", flush=True)
        ti = time.time()

        item_t = translate_item(client, cfg, item)
        done.append(item_t)

        item_elapsed = time.time() - ti
        print(f" ✓ {item_elapsed:.0f}s")

        if (qi + 1) % CHECKPOINT_EVERY == 0 or (qi + 1) == total:
            save_checkpoint(done, partial_path)
            elapsed = time.time() - t0
            done_count = qi - start_idx + 1
            remaining = (elapsed / done_count) * (total - qi - 1)
            print(f"  → {len(done)}/{total} | {elapsed:.0f}s elapsed | ~{remaining:.0f}s left (~{remaining/60:.0f}min)")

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
