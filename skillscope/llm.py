"""Thin Gemini client with an on-disk cache, so re-running an experiment costs nothing and is reproducible.

Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey). Install:  pip install google-genai
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "results" / "cache"
DEFAULT_MODEL = os.environ.get("SKILLSCOPE_MODEL", "gemini-2.5-flash")

_client = None
_last_call = 0.0
RPM = float(os.environ.get("SKILLSCOPE_RPM", "12"))  # stay under free-tier rate limits; raise on a paid key


def _throttle():
    global _last_call
    wait = 60.0 / RPM - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _get_client():
    global _client
    if _client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey")
        from google import genai
        _client = genai.Client()
    return _client


def _cache_path(kind: str, payload: dict) -> Path:
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    return CACHE / kind / f"{h}.json"


def generate_json(prompt: str, model: str | None = None, temperature: float = 0.0, retries: int = 4) -> tuple[dict, dict]:
    """Return (parsed JSON, meta) where meta has latency_ms, token counts and whether it was cached."""
    model = model or DEFAULT_MODEL
    payload = {"m": model, "t": temperature, "p": prompt}
    path = _cache_path("gen", payload)
    if path.exists():
        rec = json.loads(path.read_text())
        rec["meta"]["cached"] = True
        return rec["out"], rec["meta"]
    from google.genai import types
    client = _get_client()
    for attempt in range(retries):
        try:
            _throttle()
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature, response_mime_type="application/json"))
            ms = (time.perf_counter() - t0) * 1000
            try:
                out = json.loads(resp.text)
            except (json.JSONDecodeError, TypeError):
                out = {"_parse_error": resp.text}
            um = getattr(resp, "usage_metadata", None)
            meta = {"latency_ms": round(ms, 1), "cached": False,
                    "input_tokens": getattr(um, "prompt_token_count", None),
                    "output_tokens": getattr(um, "candidates_token_count", None)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"out": out, "meta": meta}))
            return out, meta
        except Exception as e:  # rate limits / transient errors
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 5)
            print(f"  retrying after error: {e}")


def embed(texts: list[str], model: str = "gemini-embedding-001") -> list[list[float]]:
    out, todo = [None] * len(texts), []
    for i, t in enumerate(texts):
        p = _cache_path("emb", {"m": model, "t": t})
        if p.exists():
            out[i] = json.loads(p.read_text())
        else:
            todo.append(i)
    client = _get_client()
    for s in range(0, len(todo), 50):
        batch = todo[s:s + 50]
        _throttle()
        resp = client.models.embed_content(model=model, contents=[texts[i] for i in batch])
        for i, e in zip(batch, resp.embeddings):
            out[i] = list(e.values)
            p = _cache_path("emb", {"m": model, "t": texts[i]})
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out[i]))
    return out
