#!/bin/bash
# Waits for embedder training, then evaluates the three fine-tuned configurations on test.
cd "$(dirname "$0")/.."
while [ ! -f results/finetune_embedder.json ]; do sleep 30; done
PY=.venv/Scripts/python
COMMON="--splits test --strategies section --pools 50"
$PY -m paperqa.eval_retrieval $COMMON --reranker models/reranker --tag ftrr --only rerank
$PY -m paperqa.eval_retrieval $COMMON --embedder models/embedder --tag ftemb --only dense hybrid rerank
$PY -m paperqa.eval_retrieval $COMMON --embedder models/embedder --reranker models/reranker --tag ftboth --only rerank
echo ALL_DONE
