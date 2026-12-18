# paperqa

Question answering over arXiv cs.CL papers: every answer cites its passages, and the system
refuses when the evidence is missing.

**Status:** Phase 3 (fine-tuned embedder and reranker) is done. Generation is not started. The questions were checked on a 50-question sample by an AI model, not by a person
([details](docs/DECISIONS.md)).

## Retrieval results

926 test questions over 19,558 section chunks (from `results/RESULTS.md`, written by
`python -m paperqa.report`). Models were trained on train documents only and selected on dev.

| System | recall@1 | recall@5 | recall@10 | mrr@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.569 | 0.835 | 0.902 | 0.687 | 148 |
| Dense (bge-small) | 0.363 | 0.654 | 0.737 | 0.483 | 26 |
| Hybrid (RRF) | 0.481 | 0.770 | 0.860 | 0.610 | 191 |
| Hybrid + reranker (pool 50) | 0.564 | 0.839 | 0.905 | 0.682 | 1856 |
| + fine-tuned embedder | 0.566 | 0.846 | 0.914 | 0.685 | 1858 |
| + fine-tuned reranker | 0.746 | 0.947 | 0.964 | 0.836 | 1781 |
| Both fine-tuned | 0.747 | 0.949 | 0.972 | 0.837 | 1794 |

- The base reranker improves on hybrid (recall@1 +0.083, 95% interval +0.046 to +0.120) but does
  not beat plain BM25.
- The fine-tuned reranker is what moves the numbers: recall@1 +0.183 over hybrid + base reranker
  (interval +0.147 to +0.217).
- The fine-tuned embedder helps dense (recall@1 0.363 to 0.505) and hybrid (0.481 to 0.570) on its
  own, but adds almost nothing once a reranker is applied (recall@1 +0.002 over the base).
- The questions were written from the passages, so they share many words with them, which favours
  BM25. Latency was measured on a 2 GB laptop GPU.

## Fine-tuning

Both models train on questions from the 240 train documents only; a leakage check runs before
training and fails if any train question or chunk overlaps dev or test.

```sh
make finetune-embedder   # local GPU, about 70 min on a 2 GB card
make finetune-reranker   # about 4 min on a Kaggle/Colab T4
```

The reranker was trained on a free Kaggle T4 (the script is the same; the data bundle was
uploaded as a private dataset). Dev scores are in `results/finetune_*.json`.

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
| Fine-tune embedder / reranker | `make finetune-embedder` / `make finetune-reranker` | `python -m paperqa.finetune_embedder` / `python -m paperqa.finetune_reranker` |
| Results table | `make report` | `python -m paperqa.report` |

Question generation reads `GEMINI_API_KEY` and/or `GROQ_API_KEY` from the environment, or from a
file given with `--env-file path/to/.env` (only those variables are read).

Design choices and hardware limits: [docs/DECISIONS.md](docs/DECISIONS.md).
