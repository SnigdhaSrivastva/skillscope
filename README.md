# SkillScope

**Routing and auto-evaluation for an LLM agent's skill catalog.**

An assistant that can *act* (set a timer, book a table, text a friend) has to answer three questions on every turn:
which of its many skills fits this request, should it call one at all, and are the arguments valid? SkillScope is a
benchmark and reference router for that problem. It measures how routing quality holds up as the skill catalog grows,
how retrieval, metadata and prompts each move the numbers, and whether an LLM auto-rater can be trusted to grade the
router.

```mermaid
flowchart LR
    U["User turns"] --> R{{"Hybrid retriever<br/>C++ BM25 + dense"}}
    C[("Skill catalog<br/>102 skills, JSON schemas")] --> R
    E["Gemini metadata enrichment<br/>examples, keywords, not_for"] -.-> C
    R -->|top-k skills| L["Gemini router<br/>prompt v1 / v2 / v3"]
    L -->|skill + args or abstain| V["JSON Schema validation"]
    V --> M["Metrics<br/>triggering P/R/F1, abstain,<br/>arg validity, latency, tokens"]
    V --> A["LLM auto-rater"]
    A --> K["Calibration vs gold<br/>agreement, Cohen's kappa"]
```

## What it does

| Area | What's in the repo |
|---|---|
| **Skill catalog** | 42 core skills across 17 domains with JSON-schema parameters, plus 60 look-alike distractor skills (e.g. `get_weather_forecast` vs `get_weather_alerts` vs `get_uv_index`) |
| **Eval dataset** | 318 single-turn requests (274 that need a skill, 44 that must *not* trigger one, including near-misses like "how does a smart lock work") and 35 multi-turn conversations where a later turn supplies a missing argument. Gold skill and gold arguments for every example; dev/test split by template so no phrasing leaks across splits |
| **Retrieval** | BM25 in Python and in **C++** (identical rankings, loaded via `ctypes`), a character n-gram dense baseline, Gemini embeddings, and reciprocal-rank fusion |
| **Skill metadata enrichment** | Gemini writes example requests, keywords and "not for" cases for each skill from its name and description only (never from the eval set), to close the gap between how skills are described and how people ask |
| **LLM router** | Retrieves top-k skills and has Gemini pick one (or abstain) and fill arguments; 3 prompt versions |
| **Metrics** | Retrieval recall@k; triggering precision, recall, F1; abstain accuracy on negatives; schema-valid and exact-match argument rates; latency p50/p95; prompt tokens; outcome breakdown (wrong skill same/cross domain, false trigger, missed trigger, hallucinated skill, invalid args, wrong values) |
| **Experiments** | Prompt hill-climbing on dev with one held-out test run; top-k vs whole-catalog ("attention dilution") as the catalog grows; retrieval vs catalog size; C++ vs Python latency up to 50,000 skills |
| **Auto-rater** | An LLM judge for router decisions, calibrated against the gold labels (agreement, Cohen's kappa, share of real errors caught, flag precision) |

## Results so far (offline, no LLM)

These come straight from `results/` and are reproduced by `make offline`.

**Retrieval** over 309 requests that need a skill, catalog of 102 skills, description-only metadata:

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 (C++) | 31.7% | 53.7% | 60.5% |
| Character n-gram dense | 33.0% | 60.8% | 71.8% |
| Hybrid (RRF) | 34.0% | 59.9% | 70.9% |

Keyword retrieval misses requests phrased indirectly ("will I need an umbrella in Boston?" never says *weather*).
That gap is what the enrichment step and the LLM router are measured against.

**Retrieval degrades as look-alike skills are added** (hybrid, recall@5): 70.9% at 42 skills → 59.9% at 102.

**C++ retriever vs Python**, same rankings on 100% of queries:

| Catalog size | Python p50 | C++ p50 | Speedup |
|---|---|---|---|
| 1,000 | 0.015 ms | 0.0055 ms | 2.7x |
| 10,000 | 0.149 ms | 0.0072 ms | 20.6x |
| 50,000 | 0.943 ms | 0.0148 ms | 63.9x |

**Retrieval-only router** (calls the top skill above a dev-tuned threshold; no LLM): trigger F1 33.7%, abstain
accuracy 58.6% on the test split. This is the floor the LLM router has to beat.

## Gemini results

Run `make gemini` (see below). It writes `results/REPORT.md` with the prompt hill-climbing table, held-out test
metrics, the attention-dilution chart, enrichment before/after and auto-rater calibration.

## Quickstart

```bash
git clone https://github.com/SnigdhaSrivastva/skillscope && cd skillscope
make setup          # pip install + build the C++ retriever (needs g++)
make test           # offline tests, including a full LLM-path test with a fake model
make offline        # retrieval, scaling, C++ benchmark, retrieval-only baseline, report

export GEMINI_API_KEY=...   # free key: https://aistudio.google.com/apikey
make gemini         # enrichment, sweep, dilution, auto-rater, report
```

Every Gemini response is cached under `results/cache/`, so a run that stops can be restarted and only finishes the
missing calls. Calls are paced to `SKILLSCOPE_RPM` (default 12 per minute, for the free tier); set it higher on a
paid key. Change the model with `SKILLSCOPE_MODEL` (default `gemini-2.5-flash`).

Individual commands:

```bash
python -m skillscope.cli llm --prompt v3 --k 5 --split test      # one router run
python -m skillscope.cli llm --prompt v3 --k 0 --split test      # whole catalog, no retrieval
python -m skillscope.cli rate results/runs/<run>.jsonl           # auto-rate a run and calibrate the rater
python -m skillscope.cli --enriched retrieval --gemini           # retrieval with enriched metadata + embeddings
```

## Layout

```
cpp/bm25.cpp            C++ inverted index + BM25 scoring, C API for ctypes
skillscope/retrieval.py BM25 (Python and C++), dense, Gemini embeddings, hybrid fusion
skillscope/core.py      data loading, routers, schema validation, outcome labels
skillscope/llm.py       Gemini client with disk cache, retries, rate pacing
skillscope/rater.py     LLM auto-rater and calibration
skillscope/metrics.py   metrics
skillscope/cli.py       experiments
skillscope/report.py    REPORT.md and charts
prompts/                router prompts v1-v3, rater prompt, enrichment prompt
scripts/gen_data.py     seeded generator for the catalog and eval sets
tests/                  offline tests
```

## Limitations

The requests are template-generated, so they are cleaner and less varied than real traffic, and the free-text
argument check uses token overlap rather than meaning. Distractor skills have no parameters. Treat the absolute
numbers as a controlled benchmark; the comparisons between methods are the point.

## License

MIT
