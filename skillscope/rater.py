"""LLM auto-rater for router decisions, and its calibration against the gold labels.

A rater is only trustworthy if it agrees with ground truth, so every rating run reports agreement and
Cohen's kappa against the deterministic labels, plus how many real errors the rater catches.
"""
from __future__ import annotations

import json

from .core import PROMPTS, candidate_json, conversation_text
from .metrics import cohen_kappa

# map deterministic labels onto the rater's verdict vocabulary
GOLD_TO_VERDICT = {
    "correct": "correct", "correct_abstain": "correct",
    "wrong_skill_same_domain": "wrong_skill", "wrong_skill_cross_domain": "wrong_skill", "hallucinated_skill": "wrong_skill",
    "false_trigger": "should_not_call", "missed_trigger": "missed_call",
    "invalid_args": "bad_args", "wrong_arg_values": "bad_args",
}


def rate(rows: list[dict], examples: dict, skills_by_name: dict, model: str | None = None) -> list[dict]:
    from . import llm
    template = (PROMPTS / "rater_v1.txt").read_text()
    out = []
    for r in rows:
        ex = examples[r["id"]]
        sk = skills_by_name.get(r["skill"]) if r["skill"] else None
        cands = [skills_by_name[n] for n in r["candidates"] if n in skills_by_name]
        prompt = template.format(
            conversation=conversation_text(ex["turns"]),
            call=json.dumps({"skill": r["skill"], "args": r["args"]}),
            skill_def=json.dumps(sk, indent=1) if sk else "(no skill called)",
            candidates=candidate_json(cands))
        res, _ = llm.generate_json(prompt, model=model)
        out.append({"id": r["id"], "rater_verdict": res.get("verdict", "parse_error"), "rater_reason": res.get("reason", ""),
                    "gold_verdict": GOLD_TO_VERDICT[r["label"]]})
    return out


def agreement(rated: list[dict]) -> dict:
    g = [r["gold_verdict"] for r in rated]
    p = [r["rater_verdict"] for r in rated]
    gb = [x == "correct" for x in g]
    pb = [x == "correct" for x in p]
    errors = [i for i, x in enumerate(gb) if not x]
    caught = sum(not pb[i] for i in errors)
    flagged = [i for i, x in enumerate(pb) if not x]
    return {
        "n": len(rated),
        "agreement_binary": sum(a == b for a, b in zip(gb, pb)) / len(rated) if rated else 0.0,
        "kappa_binary": cohen_kappa(gb, pb),
        "agreement_category": sum(a == b for a, b in zip(g, p)) / len(rated) if rated else 0.0,
        "kappa_category": cohen_kappa(g, p),
        "error_recall": caught / len(errors) if errors else None,      # share of real errors the rater flags
        "error_precision": caught / len(flagged) if flagged else None,  # share of flags that are real errors
        "n_real_errors": len(errors),
    }
