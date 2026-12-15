"""Tests run fully offline. The LLM is replaced by a fake that answers from the gold labels, so the whole
LLM path (routing, schema validation, labeling, metrics, rater agreement) is exercised without an API key."""
import json

import pytest

from skillscope import core, llm
from skillscope.core import LLMRouter, Prediction, args_match, label, load_examples, load_skills, schema_valid
from skillscope.metrics import cohen_kappa, trigger_metrics
from skillscope.rater import agreement, rate
from skillscope.retrieval import CppBM25, PyBM25, make_retriever


@pytest.fixture(scope="module")
def skills():
    return load_skills(enriched=False)


@pytest.fixture(scope="module")
def by_name(skills):
    return {s["name"]: s for s in skills}


def test_data_integrity(skills, by_name):
    exs = load_examples("all")
    assert len({s["name"] for s in skills}) == len(skills)
    for e in exs:
        if e["gold_skill"]:
            assert e["gold_skill"] in by_name
            assert schema_valid(by_name[e["gold_skill"]], e["gold_args"]), e
    dev_t = {e["template_id"] for e in load_examples("dev", multi=False) if e["template_id"] != "negative"}
    test_t = {e["template_id"] for e in load_examples("test", multi=False) if e["template_id"] != "negative"}
    assert not dev_t & test_t, "a template leaks across the dev/test split"


def test_cpp_matches_python(skills):
    py, cpp = PyBM25(skills), CppBM25(skills)
    for e in load_examples("all")[:120]:
        q = core.retrieval_query(e["turns"])
        a, b = py.search(q, 10), cpp.search(q, 10)
        assert [i for i, _ in a] == [i for i, _ in b]
        assert all(abs(x - y) < 1e-3 for (_, x), (_, y) in zip(a, b))


def test_args_match_rules():
    assert args_match({"minutes": "10"}, {"minutes": 10})
    assert args_match({"body": "I'm on my way!"}, {"body": "I'm on my way"})
    assert not args_match({"city": "Boston"}, {"city": "Denver"})
    assert not args_match({}, {"city": "Denver"})


def test_labels(by_name):
    ex = {"gold_skill": "set_timer", "gold_args": {"minutes": 10}}
    assert label(Prediction("x", "set_timer", {"minutes": 10}), ex, by_name, True) == "correct"
    assert label(Prediction("x", "set_timer", {"minutes": "10"}), ex, by_name, True) == "invalid_args"
    assert label(Prediction("x", "set_timer", {"minutes": 5}), ex, by_name, True) == "wrong_arg_values"
    assert label(Prediction("x", "set_alarm", {}), ex, by_name, True) == "wrong_skill_same_domain"
    assert label(Prediction("x", "made_up", {}), ex, by_name, True) == "hallucinated_skill"
    assert label(Prediction("x", None), ex, by_name, True) == "missed_trigger"
    neg = {"gold_skill": None, "gold_args": {}}
    assert label(Prediction("x", None), neg, by_name, True) == "correct_abstain"
    assert label(Prediction("x", "set_timer", {}), neg, by_name, True) == "false_trigger"


def test_metrics():
    m = trigger_metrics([], ["a", "b", None, None], ["a", "c", None, "a"])
    assert m["trigger_precision"] == pytest.approx(1 / 3)
    assert m["trigger_recall"] == pytest.approx(0.5)
    assert m["abstain_accuracy"] == pytest.approx(0.5)
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)


def test_llm_path_with_fake_model(monkeypatch, skills, by_name):
    exs = load_examples("test")[:40]
    gold = {core.conversation_text(e["turns"]): e for e in exs}

    def fake_generate(prompt, model=None, **kw):
        if prompt.startswith("You are grading"):
            call = json.loads(prompt.split("Router call:\n")[1].split("\n")[0])
            conv = prompt.split("Conversation:\n")[1].split("\n\nRouter call:")[0]
            ok = call["skill"] == gold[conv]["gold_skill"]
            return {"verdict": "correct" if ok else "wrong_skill", "reason": "fake"}, {"latency_ms": 1.0}
        conv = prompt.split("Conversation:\n")[1].split("\n\nReply with JSON")[0]
        e = gold[conv]
        return {"skill": e["gold_skill"], "args": e["gold_args"]}, {"latency_ms": 1.0, "input_tokens": 100}

    monkeypatch.setattr(llm, "generate_json", fake_generate)
    router = LLMRouter(make_retriever("hybrid", skills), skills, "v3", k=None)  # whole catalog: gold always visible
    rows = []
    for e in exs:
        p = router(e)
        rows.append({"id": p.id, "skill": p.skill, "args": p.args, "candidates": p.candidates[:5],
                     "label": label(p, e, by_name, True)})
    assert all(r["label"] in ("correct", "correct_abstain") for r in rows)
    rated = rate(rows, {e["id"]: e for e in exs}, by_name)
    assert agreement(rated)["agreement_binary"] == 1.0
