# SkillScope
PY ?= python3

.PHONY: setup data test offline gemini report clean

setup:            ## install dependencies and build the C++ retriever
	$(PY) -m pip install -r requirements.txt
	mkdir -p build && g++ -O3 -std=c++17 -shared -fPIC cpp/bm25.cpp -o build/libbm25.so

data:             ## regenerate the benchmark (seeded, reproducible)
	$(PY) scripts/gen_data.py

test:
	$(PY) -m pytest -q

offline:          ## everything that needs no API key
	$(PY) -m skillscope.cli retrieval
	$(PY) -m skillscope.cli scaling
	$(PY) -m skillscope.cli baseline
	$(PY) -m skillscope.cli bench
	$(PY) -m skillscope.cli report

gemini:           ## full Gemini pipeline (needs GEMINI_API_KEY); about 1,600 calls, cached and resumable
	$(PY) -m skillscope.cli enrich
	$(PY) -m skillscope.cli --enriched retrieval --gemini
	$(PY) -m skillscope.cli --enriched scaling
	$(PY) -m skillscope.cli --enriched baseline
	$(PY) -m skillscope.cli --enriched sweep
	$(PY) -m skillscope.cli --enriched dilution --limit 60
	$(PY) -m skillscope.cli --enriched rate $$(ls results/runs/llm_v*_k[0-9]*_test_enriched.jsonl | head -1)
	$(PY) -m skillscope.cli report

report:
	$(PY) -m skillscope.cli report
