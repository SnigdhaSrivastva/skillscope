"""SkillScope command line.

Offline (no API key):  retrieval | scaling | bench | baseline | report
With GEMINI_API_KEY:   llm | sweep | dilution | rate | report
Run `python -m skillscope.cli --help` for options.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import core
from .core import ROOT, LLMRouter, RetrievalRouter, label, load_examples, load_skills, retrieval_query
from .metrics import arg_metrics, error_breakdown, latency, recall_at_k, trigger_metrics
from .retrieval import CppBM25, PyBM25, make_retriever

RES = ROOT / "results"
RUNS = RES / "runs"


def _sfx():
    return "_enriched" if core.USE_ENRICHED else ""


def _save(name, obj):
    name = name.replace(".json", _sfx() + ".json")
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2))
    print(f"wrote results/{name}")


def _rank(retriever, skills, examples, k=10):
    ranked, ms = [], []
    for ex in examples:
        t0 = time.perf_counter()
        hits = retriever.search(retrieval_query(ex["turns"]), k)
        ms.append((time.perf_counter() - t0) * 1000)
        ranked.append([skills[i]["name"] for i, _ in hits])
    return ranked, ms


# ----------------------------------------------------------------------------- offline commands
def cmd_retrieval(a):
    skills, exs = load_skills(), load_examples("all")
    kinds = ["bm25_py", "bm25_cpp", "dense_char", "hybrid"] + (["dense_gemini", "hybrid_gemini"] if a.gemini else [])
    out = {}
    for kind in kinds:
        r = make_retriever(kind, skills)
        ranked, ms = _rank(r, skills, exs)
        out[kind] = {**recall_at_k(ranked, [e["gold_skill"] for e in exs]), **latency(ms)}
        print(f"{kind:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in out[kind].items()))
    _save("retrieval.json", {"catalog_size": len(skills), "n_queries": sum(e["gold_skill"] is not None for e in exs),
                             "retrievers": out})


def cmd_scaling(a):
    exs = load_examples("all")
    out = {}
    for n in (42, 62, 82, 102):
        skills = load_skills(n)
        r = make_retriever(a.retriever, skills)
        ranked, _ = _rank(r, skills, exs)
        out[str(n)] = recall_at_k(ranked, [e["gold_skill"] for e in exs], ks=(1, 3, 5))
        print(n, out[str(n)])
    _save("scaling.json", {"retriever": a.retriever, "by_catalog_size": out})


def _synthetic_catalog(n, seed=0):
    base = load_skills(enriched=False)
    vocab = sorted({w for s in base for w in (s["name"].replace("_", " ") + " " + s["description"]).lower().split()})
    rng = random.Random(seed)
    cat = list(base)
    while len(cat) < n:
        words = rng.sample(vocab, 8)
        cat.append({"name": "_".join(words[:3]), "domain": "synthetic", "description": " ".join(words),
                    "parameters": {"type": "object", "properties": {}}})
    return cat


def cmd_bench(a):
    exs = load_examples("all")
    queries = [retrieval_query(e["turns"]) for e in exs]
    out = {}
    for n in (1_000, 10_000, 50_000):
        cat = _synthetic_catalog(n)
        row = {}
        for cls in (PyBM25, CppBM25):
            r = cls(cat)
            for q in queries[:20]:
                r.search(q, 10)  # warm-up
            ms = []
            for q in queries:
                t0 = time.perf_counter()
                r.search(q, 10)
                ms.append((time.perf_counter() - t0) * 1000)
            row[cls.name] = latency(ms)
        row["speedup_p50"] = row["bm25_py"]["p50_ms"] / row["bm25_cpp"]["p50_ms"]
        out[n] = row
        print(n, json.dumps(row))
    # the two implementations must rank identically
    cat = _synthetic_catalog(10_000)
    py, cpp = PyBM25(cat), CppBM25(cat)
    same = np.mean([[i for i, _ in py.search(q, 10)] == [i for i, _ in cpp.search(q, 10)] for q in queries])
    out["top10_identical_rate"] = float(same)
    print("top-10 identical rate:", same)
    _save("latency_bench.json", out)


def _run(router, exs, skills, with_args):
    by_name = {s["name"]: s for s in skills}
    rows = []
    for i, ex in enumerate(exs):
        p = router(ex)
        rows.append({**asdict(p), "label": label(p, ex, by_name, with_args), "gold_skill": ex["gold_skill"],
                     "gold_args": ex["gold_args"], "query": ex["query"]})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(exs)}")
    return rows


def _summarize(rows):
    labels = [r["label"] for r in rows]
    m = trigger_metrics(labels, [r["gold_skill"] for r in rows], [r["skill"] for r in rows])
    m.update(arg_metrics(labels))
    m["retrieval_latency"] = latency([r["retrieval_ms"] for r in rows])
    if any(r.get("llm_ms") for r in rows):
        m["llm_latency"] = latency([r["llm_ms"] for r in rows])
        toks = [r["input_tokens"] for r in rows if r.get("input_tokens")]
        if toks:
            m["mean_input_tokens"] = float(np.mean(toks))
    m["outcomes"] = error_breakdown(labels)
    return m


def cmd_baseline(a):
    skills = load_skills()
    out = {}
    for kind in ("bm25_cpp", "hybrid"):
        r = make_retriever(kind, skills)
        dev = load_examples("dev")
        # choose the abstain threshold on dev only
        top1 = []
        for e in dev:
            h = r.search(retrieval_query(e["turns"]), 1)
            top1.append((skills[h[0][0]]["name"], h[0][1]) if h else (None, 0.0))
        golds = [e["gold_skill"] for e in dev]

        def dev_f1(t):
            return trigger_metrics([], golds, [n if s >= t else None for n, s in top1])["trigger_f1"]

        best = max(sorted({s for _, s in top1}) + [0.0], key=dev_f1)
        rows = _run(RetrievalRouter(r, skills, best), load_examples("test"), skills, with_args=False)
        out[kind] = {"threshold": best, **_summarize(rows)}
        RUNS.mkdir(parents=True, exist_ok=True)
        with open(RUNS / f"baseline_{kind}{_sfx()}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(kind, {k: round(v, 3) for k, v in out[kind].items() if isinstance(v, float)})
    _save("baseline.json", out)


# ----------------------------------------------------------------------------- LLM commands
def _llm_run(prompt, k, retriever_kind, split, n_skills=None, model=None, limit=None, tag=None):
    skills = load_skills(n_skills)
    exs = load_examples(split)
    if limit:
        exs = random.Random(0).sample(exs, min(limit, len(exs)))
    router = LLMRouter(make_retriever(retriever_kind, skills), skills, prompt, k, model)
    rows = _run(router, exs, skills, with_args=True)
    name = (tag or f"llm_{prompt}_k{k or 'all'}_{retriever_kind}_{split}" + (f"_n{n_skills}" if n_skills else "")) + _sfx()
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / f"{name}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    m = {"prompt": prompt, "k": k, "retriever": retriever_kind, "split": split,
         "catalog_size": len(skills), **_summarize(rows)}
    (RUNS / f"{name}.json").write_text(json.dumps(m, indent=2))
    print(name, {kk: round(v, 3) for kk, v in m.items() if isinstance(v, float)})
    return m


def cmd_llm(a):
    _llm_run(a.prompt, None if a.k == 0 else a.k, a.retriever, a.split, model=a.model, limit=a.limit)


def cmd_sweep(a):
    """Prompt hill-climbing on dev, then one held-out test run of the winner, plus a no-retrieval ablation.
    Stage 1 compares prompt versions at k=5; stage 2 tunes k for the best prompt."""
    log = []

    def dev(prompt, k):
        m = _llm_run(prompt, k, a.retriever, "dev", model=a.model)
        log.append({"prompt": prompt, "k": k, "dev_end_to_end": m.get("end_to_end_accuracy"),
                    "dev_trigger_f1": m["trigger_f1"], "dev_abstain": m["abstain_accuracy"],
                    "dev_arg_exact": m.get("arg_exact")})

    for prompt in ("v1", "v2", "v3"):
        dev(prompt, 5)
    best_prompt = max(log, key=lambda x: x["dev_end_to_end"] or 0)["prompt"]
    for k in (3, 10):
        dev(best_prompt, k)
    best = max(log, key=lambda x: x["dev_end_to_end"] or 0)
    test = _llm_run(best["prompt"], best["k"], a.retriever, "test", model=a.model)
    full = _llm_run(best["prompt"], None, a.retriever, "test", model=a.model)
    _save("sweep.json", {"dev_log": log, "best": best, "test": test, "test_full_catalog_no_retrieval": full})


def cmd_dilution(a):
    """LLM accuracy as the catalog grows, with the whole catalog in the prompt vs a retrieved top-k shortlist."""
    out = {}
    for n in (42, 62, 82, 102):
        full = _llm_run(a.prompt, None, a.retriever, "test", n_skills=n, model=a.model, limit=a.limit)
        topk = _llm_run(a.prompt, a.k, a.retriever, "test", n_skills=n, model=a.model, limit=a.limit)
        out[str(n)] = {"full_catalog": full.get("end_to_end_accuracy"), "full_tokens": full.get("mean_input_tokens"),
                  f"top{a.k}": topk.get("end_to_end_accuracy"), f"top{a.k}_tokens": topk.get("mean_input_tokens")}
        print(n, out[str(n)])
    _save("dilution.json", {"prompt": a.prompt, "k": a.k, "by_catalog_size": out})


def cmd_rate(a):
    from .rater import agreement, rate
    rows = [json.loads(l) for l in open(a.run)]
    exs = {e["id"]: e for e in load_examples("all")}
    by_name = {s["name"]: s for s in load_skills()}
    rated = rate(rows, exs, by_name, model=a.model)
    res = agreement(rated)
    print(json.dumps(res, indent=2))
    stem = Path(a.run).stem
    with open(RUNS / f"{stem}.rated.jsonl", "w") as f:
        for r in rated:
            f.write(json.dumps(r) + "\n")
    _save("rater.json", {"run": stem, **res})


def cmd_enrich(a):
    """Have Gemini write retrieval metadata (examples, keywords, not_for) for every skill, from its name,
    description and parameters only. The eval set is never shown to the model."""
    from . import llm
    template = (core.PROMPTS / "enrich_v1.txt").read_text()
    skills = load_skills(enriched=False)
    for i, s in enumerate(skills):
        out, _ = llm.generate_json(template.format(name=s["name"], description=s["description"],
                                                   params=json.dumps(s["parameters"].get("properties", {}))), model=a.model)
        for key in ("examples", "keywords", "not_for"):
            s[key] = [str(x) for x in out.get(key, [])][:12]
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(skills)}")
    (core.DATA / "skills_enriched.json").write_text(json.dumps(skills, indent=1))
    print("wrote data/skills_enriched.json")


def cmd_report(a):
    from .report import build
    build()


def main():
    p = argparse.ArgumentParser(prog="skillscope")
    p.add_argument("--enriched", action="store_true", help="use Gemini-enriched skill metadata (run `enrich` first)")
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("enrich"); s.add_argument("--model", default=None); s.set_defaults(f=cmd_enrich)
    s = sub.add_parser("retrieval"); s.add_argument("--gemini", action="store_true"); s.set_defaults(f=cmd_retrieval)
    s = sub.add_parser("scaling"); s.add_argument("--retriever", default="hybrid"); s.set_defaults(f=cmd_scaling)
    s = sub.add_parser("bench"); s.set_defaults(f=cmd_bench)
    s = sub.add_parser("baseline"); s.set_defaults(f=cmd_baseline)
    for name, fn in (("llm", cmd_llm), ("sweep", cmd_sweep), ("dilution", cmd_dilution)):
        s = sub.add_parser(name)
        s.add_argument("--prompt", default="v3")
        s.add_argument("--k", type=int, default=5, help="top-k skills shown to the LLM (0 = whole catalog)")
        s.add_argument("--retriever", default="hybrid")
        s.add_argument("--split", default="test")
        s.add_argument("--model", default=None)
        s.add_argument("--limit", type=int, default=None)
        s.set_defaults(f=fn)
    s = sub.add_parser("rate"); s.add_argument("run"); s.add_argument("--model", default=None); s.set_defaults(f=cmd_rate)
    s = sub.add_parser("report"); s.set_defaults(f=cmd_report)
    a = p.parse_args()
    core.USE_ENRICHED = a.enriched
    a.f(a)


if __name__ == "__main__":
    main()
