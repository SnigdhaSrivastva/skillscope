"""Metrics: retrieval recall@k, triggering precision/recall/F1, argument validity, latency, rater agreement."""
from __future__ import annotations

from collections import Counter

import numpy as np


def recall_at_k(ranked: list[list[str]], gold: list[str], ks=(1, 3, 5, 10)) -> dict:
    out = {}
    pos = [(r, g) for r, g in zip(ranked, gold) if g is not None]
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([g in r[:k] for r, g in pos])) if pos else 0.0
    return out


def trigger_metrics(labels: list[str], golds: list[str | None], preds: list[str | None]) -> dict:
    n_pos = sum(g is not None for g in golds)
    n_neg = len(golds) - n_pos
    called = sum(p is not None for p in preds)
    right_skill = sum(p is not None and p == g for p, g in zip(preds, golds))
    prec = right_skill / called if called else 0.0
    rec = right_skill / n_pos if n_pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    abstain = sum(p is None for p, g in zip(preds, golds) if g is None) / n_neg if n_neg else 0.0
    return {"trigger_precision": prec, "trigger_recall": rec, "trigger_f1": f1, "abstain_accuracy": abstain,
            "n": len(golds), "n_positive": n_pos, "n_negative": n_neg}


def arg_metrics(labels: list[str]) -> dict:
    right = [l for l in labels if l in ("correct", "invalid_args", "wrong_arg_values")]
    if not right:
        return {}
    return {"arg_schema_valid": 1 - right.count("invalid_args") / len(right),
            "arg_exact": right.count("correct") / len(right),
            "end_to_end_accuracy": sum(l in ("correct", "correct_abstain") for l in labels) / len(labels)}


def latency(ms: list[float | None]) -> dict:
    v = [m for m in ms if m is not None]
    if not v:
        return {}
    return {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95))}


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def error_breakdown(labels: list[str]) -> dict:
    c = Counter(labels)
    return dict(sorted(c.items(), key=lambda x: -x[1]))
