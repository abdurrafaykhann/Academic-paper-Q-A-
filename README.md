# paperqa

Question answering over arXiv cs.CL papers: every answer cites its passages, and the system
refuses when the evidence is missing.

**Status:** Phase 1 (corpus and eval set). The questions are generated; a 50-question sample was
checked by an AI model, not by a person ([details](docs/DECISIONS.md)). No retrieval or generation results exist yet.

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
| Generate questions (Gemini/Groq key) | `make questions` | `python -m paperqa.evalset questions` |

Question generation reads `GEMINI_API_KEY` and/or `GROQ_API_KEY` from the environment, or from a
file given with `--env-file path/to/.env` (only those variables are read).

Design choices and hardware limits: [docs/DECISIONS.md](docs/DECISIONS.md).
