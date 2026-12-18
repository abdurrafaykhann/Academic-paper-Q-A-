# paperqa

Question answering over arXiv cs.CL papers: every answer cites its passages, and the system
refuses when the evidence is missing.

**Status:** Phase 2 (retrieval baselines and reranker) is done. Fine-tuning and generation are not
started. The questions were checked on a 50-question sample by an AI model, not by a person
([details](docs/DECISIONS.md)).

## Retrieval results so far

926 test questions over 22,075 section chunks (from `results/RESULTS.md`, written by
`python -m paperqa.report`).

| System | recall@1 | recall@5 | recall@10 | mrr@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.569 | 0.835 | 0.902 | 0.687 | 148 |
| Dense (bge-small) | 0.363 | 0.654 | 0.737 | 0.483 | 26 |
| Hybrid (RRF) | 0.481 | 0.770 | 0.860 | 0.610 | 191 |
| Hybrid + reranker (pool 50) | 0.564 | 0.839 | 0.905 | 0.682 | 1856 |
| Fine-tuned rows | not run | | | | |

The reranker improves on hybrid (recall@1 +0.083, 95% interval +0.046 to +0.120), but it does not
beat plain BM25 (recall@10 0.905 against 0.902). The questions were written from the passages, so
they share many words with them, which favours BM25. Latency was measured on a 2 GB laptop GPU.

## Setup

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
```

Activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere).

## Setup for the model stages

```sh
uv pip install --python .venv -r requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

## Pipeline

| Step | `make` | Without `make` |
|---|---|---|
| Tests (offline) | `make test` | `python -m pytest -q` |
| Offline end-to-end check | `make smoke` | `python -m paperqa.smoke` |
| Download and extract 400 papers | `make ingest` | `python -m paperqa.ingest` |
| Split by document | `make splits` | `python -m paperqa.evalset splits` |
| Count question-generation calls | `make questions-dry` | `python -m paperqa.evalset questions --dry-run` |
| Generate questions (Gemini/Groq key) | `make questions` | `python -m paperqa.evalset questions` |
| Retrieval baselines and ablations | `make retrieval` | `python -m paperqa.eval_retrieval` |
| Results table | `make report` | `python -m paperqa.report` |

Question generation reads `GEMINI_API_KEY` and/or `GROQ_API_KEY` from the environment, or from a
file given with `--env-file path/to/.env` (only those variables are read).

Design choices and hardware limits: [docs/DECISIONS.md](docs/DECISIONS.md).
