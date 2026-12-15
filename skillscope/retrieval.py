"""Skill retrieval: sparse (BM25, Python and C++), dense, and hybrid fusion.

The router shortlists k candidate skills before an LLM sees them. Keeping that shortlist small and
accurate is what lets the model navigate a large catalog without attention dilution.
"""
from __future__ import annotations

import ctypes
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .text import skill_text, tokenize

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / "libbm25.so"


class Retriever:
    name = "base"

    def search(self, query: str, k: int) -> list[tuple[int, float]]:  # (skill index, score)
        raise NotImplementedError


class PyBM25(Retriever):
    name = "bm25_py"

    def __init__(self, skills, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(skill_text(s))) for s in skills]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.post = defaultdict(list)
        for i, d in enumerate(self.docs):
            for t, c in d.items():
                self.post[t].append((i, c))

    def search(self, query, k):
        scores = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.post[t]:
                norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def build_cpp() -> Path:
    LIB.parent.mkdir(exist_ok=True)
    src = ROOT / "cpp" / "bm25.cpp"
    if not LIB.exists() or LIB.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(LIB)], check=True)
    return LIB


class CppBM25(Retriever):
    """Same scoring as PyBM25, served by the C++ index through ctypes."""
    name = "bm25_cpp"

    def __init__(self, skills, k1=1.2, b=0.75):
        lib = ctypes.CDLL(str(build_cpp()))
        lib.bm25_create.restype = ctypes.c_void_p
        lib.bm25_create.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.bm25_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.bm25_finalize.argtypes = [ctypes.c_void_p]
        lib.bm25_query.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
        lib.bm25_free.argtypes = [ctypes.c_void_p]
        self.lib = lib
        self.h = lib.bm25_create(k1, b)
        for s in skills:
            lib.bm25_add(self.h, " ".join(tokenize(skill_text(s))).encode())
        lib.bm25_finalize(self.h)
        self.cap = len(skills)
        self._ids = (ctypes.c_int * self.cap)()
        self._sc = (ctypes.c_float * self.cap)()

    def search(self, query, k):
        k = min(k, self.cap)
        n = self.lib.bm25_query(self.h, " ".join(tokenize(query)).encode(), k, self._ids, self._sc)
        return [(self._ids[i], float(self._sc[i])) for i in range(n)]

    def __del__(self):
        try:
            self.lib.bm25_free(self.h)
        except Exception:
            pass


class CharNgramDense(Retriever):
    """Offline dense baseline: TF-IDF over character 3-5 grams, cosine similarity.
    Catches partial-word overlap that BM25 misses. Swap in GeminiEmbedRetriever for real semantics."""
    name = "dense_char"

    def __init__(self, skills, n_min=3, n_max=5):
        self.n = (n_min, n_max)
        docs = [self._grams(skill_text(s)) for s in skills]
        vocab = sorted({g for d in docs for g in d})
        self.vid = {g: i for i, g in enumerate(vocab)}
        df = np.zeros(len(vocab))
        for d in docs:
            for g in d:
                df[self.vid[g]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1
        self.mat = np.stack([self._vec(d) for d in docs])

    def _grams(self, text):
        t = " " + " ".join(tokenize(text)) + " "
        return Counter(t[i:i + n] for n in range(self.n[0], self.n[1] + 1) for i in range(len(t) - n + 1))

    def _vec(self, grams):
        v = np.zeros(len(self.vid))
        for g, c in grams.items():
            j = self.vid.get(g)
            if j is not None:
                v[j] = (1 + math.log(c)) * self.idf[j]
        nrm = np.linalg.norm(v)
        return v / nrm if nrm else v

    def search(self, query, k):
        sims = self.mat @ self._vec(self._grams(query))
        top = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in top if sims[i] > 0]


class GeminiEmbedRetriever(Retriever):
    """Dense retrieval with Gemini embeddings (needs GEMINI_API_KEY). Embeddings are cached on disk."""
    name = "dense_gemini"

    def __init__(self, skills, model="gemini-embedding-001"):
        from .llm import embed
        self.embed = lambda texts: np.array(embed(texts, model=model))
        m = self.embed([skill_text(s) for s in skills])
        self.mat = m / np.linalg.norm(m, axis=1, keepdims=True)

    def search(self, query, k):
        q = self.embed([query])[0]
        sims = self.mat @ (q / np.linalg.norm(q))
        top = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in top]


class Hybrid(Retriever):
    """Reciprocal-rank fusion of several retrievers. The fused score is kept for the abstain threshold."""

    def __init__(self, retrievers, rrf_k=60, depth=50):
        self.rs, self.rrf_k, self.depth = retrievers, rrf_k, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query, k):
        fused = defaultdict(float)
        for r in self.rs:
            for rank, (i, _) in enumerate(r.search(query, self.depth)):
                fused[i] += 1.0 / (self.rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]


def make_retriever(kind: str, skills):
    if kind == "bm25_py":
        return PyBM25(skills)
    if kind == "bm25_cpp":
        return CppBM25(skills)
    if kind == "dense_char":
        return CharNgramDense(skills)
    if kind == "dense_gemini":
        return GeminiEmbedRetriever(skills)
    if kind == "hybrid":
        return Hybrid([CppBM25(skills), CharNgramDense(skills)])
    if kind == "hybrid_gemini":
        return Hybrid([CppBM25(skills), GeminiEmbedRetriever(skills)])
    raise ValueError(kind)
