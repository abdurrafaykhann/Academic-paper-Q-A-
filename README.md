# paperqa

Question answering over arXiv cs.CL papers: every answer cites its passages, and the system
refuses when the evidence is missing.

**Status:** Phase 1 (corpus and eval set). No retrieval or generation results exist yet.

## Setup

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
```

Activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere).

## Pipeline

| Step | `make` | Without `make` |
|---|---|---|
| Tests (offline) | `make test` | `python -m pytest -q` |
| Offline end-to-end check | `make smoke` | `python -m paperqa.smoke` |
| Download and extract 400 papers | `make ingest` | `python -m paperqa.ingest` |
| Split by document | `make splits` | `python -m paperqa.evalset splits` |
| Count question-generation calls | `make questions-dry` | `python -m paperqa.evalset questions --dry-run` |
| Generate questions (needs `ANTHROPIC_API_KEY`) | `make questions` | `python -m paperqa.evalset questions` |

Design choices and hardware limits: [docs/DECISIONS.md](docs/DECISIONS.md).
