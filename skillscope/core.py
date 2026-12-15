"""Data loading, routers (retrieval-only and LLM), argument validation, and labeling of each prediction."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROMPTS = ROOT / "prompts"

FREE_TEXT = {"body", "message", "title", "text", "query", "item", "restaurant"}


# ----------------------------------------------------------------------------- data
USE_ENRICHED = False  # set by the CLI's --enriched flag


def load_skills(n: int | None = None, enriched: bool | None = None) -> list[dict]:
    """All skills, or the first n (core skills first, then distractors), for catalog-scaling runs.
    With enriched=True, skills carry Gemini-written examples/keywords from data/skills_enriched.json."""
    enriched = USE_ENRICHED if enriched is None else enriched
    path = DATA / ("skills_enriched.json" if enriched else "skills.json")
    if enriched and not path.exists():
        raise FileNotFoundError("data/skills_enriched.json not found: run `python -m skillscope.cli enrich` first")
    skills = json.loads(path.read_text())
    return skills if n is None else skills[:n]


def load_examples(split: str = "all", multi: bool = True) -> list[dict]:
    ex = [json.loads(l) for l in open(DATA / "eval_single.jsonl")]
    for e in ex:
        e["turns"] = [{"role": "user", "text": e["query"]}]
    if split != "all":
        ex = [e for e in ex if e["split"] == split]
    if multi and split in ("all", "test"):
        for l in open(DATA / "eval_multi.jsonl"):
            m = json.loads(l)
            m["split"] = "test"
            m["query"] = " ".join(t["text"] for t in m["turns"] if t["role"] == "user")
            ex.append(m)
    return ex


def conversation_text(turns) -> str:
    return "\n".join(f"{t['role'].capitalize()}: {t['text']}" for t in turns)


def retrieval_query(turns) -> str:
    # route on everything the user said, latest turn last (earlier turns carry the intent)
    return " ".join(t["text"] for t in turns if t["role"] == "user")


# ----------------------------------------------------------------------------- prediction
@dataclass
class Prediction:
    id: str
    skill: str | None
    args: dict = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    retrieval_ms: float = 0.0
    llm_ms: float | None = None
    input_tokens: int | None = None
    raw: dict | None = None


class RetrievalRouter:
    """Baseline router with no LLM: call the top retrieved skill if its score clears a threshold, else abstain.
    It cannot fill arguments, so it is scored on triggering only."""

    def __init__(self, retriever, skills, threshold: float, k: int = 5):
        self.r, self.skills, self.t, self.k = retriever, skills, threshold, k

    def __call__(self, ex) -> Prediction:
        t0 = time.perf_counter()
        hits = self.r.search(retrieval_query(ex["turns"]), self.k)
        ms = (time.perf_counter() - t0) * 1000
        cands = [self.skills[i]["name"] for i, _ in hits]
        skill = cands[0] if hits and hits[0][1] >= self.t else None
        return Prediction(ex["id"], skill, {}, cands, ms)


def candidate_json(skills) -> str:
    return json.dumps([{"name": s["name"], "description": s["description"], "parameters": s["parameters"]}
                       for s in skills], indent=1)


class LLMRouter:
    """Retrieve top-k skills (or pass the whole catalog when k is None), then let the LLM choose and fill args."""

    def __init__(self, retriever, skills, prompt_version="v2", k: int | None = 5, model: str | None = None):
        from . import llm
        self.llm, self.r, self.skills, self.k, self.model = llm, retriever, skills, k, model
        self.template = (PROMPTS / f"selector_{prompt_version}.txt").read_text()

    def __call__(self, ex) -> Prediction:
        t0 = time.perf_counter()
        if self.k is None:
            idx = list(range(len(self.skills)))
        else:
            idx = [i for i, _ in self.r.search(retrieval_query(ex["turns"]), self.k)]
        rms = (time.perf_counter() - t0) * 1000
        cands = [self.skills[i] for i in idx]
        prompt = self.template.format(candidates=candidate_json(cands), conversation=conversation_text(ex["turns"]))
        out, meta = self.llm.generate_json(prompt, model=self.model)
        skill = out.get("skill") if isinstance(out, dict) else None
        if isinstance(skill, str) and skill.strip().lower() in ("", "null", "none"):
            skill = None
        args = out.get("args") or {} if isinstance(out, dict) else {}
        return Prediction(ex["id"], skill, args if isinstance(args, dict) else {}, [s["name"] for s in cands], rms,
                          meta.get("latency_ms"), meta.get("input_tokens"), out)


# ----------------------------------------------------------------------------- labeling
def _norm(v):
    if isinstance(v, str):
        return re.sub(r"[^a-z0-9$. ]", "", v.lower()).strip().removeprefix("$")
    return v


def _tok_f1(a: str, b: str) -> float:
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    if not ta or not tb:
        return float(ta == tb)
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    p, r = inter / len(ta), inter / len(tb)
    return 2 * p * r / (p + r)


def args_match(pred: dict, gold: dict) -> bool:
    for k, gv in gold.items():
        if k not in pred:
            return False
        pv = pred[k]
        if isinstance(gv, (int, float)) and not isinstance(gv, bool):
            try:
                if abs(float(str(pv).removeprefix("$")) - float(gv)) > 1e-6:
                    return False
            except ValueError:
                return False
        elif k in FREE_TEXT:
            if _tok_f1(str(pv), str(gv)) < 0.6:
                return False
        elif _norm(str(pv)) != _norm(str(gv)):
            return False
    return True


def schema_valid(skill: dict, args: dict) -> bool:
    try:
        jsonschema.validate(args, skill["parameters"])
        return True
    except jsonschema.ValidationError:
        return False


def label(pred: Prediction, ex: dict, skills_by_name: dict, with_args: bool) -> str:
    """Ground-truth outcome category for one prediction."""
    gold = ex["gold_skill"]
    if pred.skill is not None and pred.skill not in skills_by_name:
        return "hallucinated_skill"
    if gold is None:
        return "correct_abstain" if pred.skill is None else "false_trigger"
    if pred.skill is None:
        return "missed_trigger"
    if pred.skill != gold:
        same = skills_by_name[pred.skill]["domain"] == skills_by_name[gold]["domain"]
        return "wrong_skill_same_domain" if same else "wrong_skill_cross_domain"
    if not with_args:
        return "correct"
    if not schema_valid(skills_by_name[gold], pred.args):
        return "invalid_args"
    if not args_match(pred.args, ex["gold_args"]):
        return "wrong_arg_values"
    return "correct"
