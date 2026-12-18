PY ?= python
SEED ?= 13

.PHONY: install lint format test smoke ingest splits questions-dry questions review retrieval report finetune-embedder finetune-reranker

install:
	$(PY) -m pip install -r requirements.txt

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

test:
	$(PY) -m pytest -q

smoke:
	$(PY) -m paperqa.smoke --seed $(SEED)

ingest:
	$(PY) -m paperqa.ingest --n 400 --seed $(SEED)

splits:
	$(PY) -m paperqa.evalset splits --seed $(SEED)

questions-dry:
	$(PY) -m paperqa.evalset questions --seed $(SEED) --dry-run

questions:
	$(PY) -m paperqa.evalset questions --seed $(SEED)

review:
	$(PY) -m paperqa.evalset review --seed $(SEED) --n 50

retrieval:
	$(PY) -m paperqa.eval_retrieval --seed $(SEED)

report:
	$(PY) -m paperqa.report

finetune-embedder:
	$(PY) -m paperqa.finetune_embedder --seed $(SEED) --grad-checkpoint

finetune-reranker:
	$(PY) -m paperqa.finetune_reranker --seed $(SEED)
