"""Shared tokenizer, plus a small synonym table used to describe skills (not queries)."""
import re

STOP = set("""a an the to for of in on at by with and or is are be it this that my me i you your
what whats what's how do does can could would should will please some any from into about""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in toks if t not in STOP]


def _stem(t: str) -> str:
    # deliberately tiny suffix stripper: good enough for short skill descriptions, no dependency
    for suf in ("ing", "ies", "es", "s", "ed"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def skill_text(skill: dict) -> str:
    """The text indexed for a skill: its name (split on underscores), description and parameter docs."""
    parts = [skill["name"].replace("_", " "), skill["description"]]
    for p, spec in skill["parameters"].get("properties", {}).items():
        parts.append(f"{p.replace('_', ' ')} {spec.get('description', '')}")
    # optional metadata written by `skillscope enrich` (never derived from the eval set)
    parts += skill.get("keywords", []) + skill.get("examples", [])
    return " ".join(parts)
