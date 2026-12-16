# Decisions

Defaults picked where the brief was ambiguous or the hardware forced a choice.

## Hardware (checked 2026-12-17)

| | |
|---|---|
| GPU | NVIDIA MX550, 2 GB VRAM |
| CPU | Intel i5-1235U, 10 cores / 12 threads |
| RAM | 7.7 GB total (0.7 GB free at the time of the check) |
| Disk | 29 GB free |

- QLoRA on Qwen2.5-1.5B will not be run locally: 2 GB of VRAM is too little to train it.
  `train_generator.py` will ship with a documented Colab/Kaggle command (Phase 4).
- Embedder and reranker fine-tuning will be tried locally with small batches (Phase 3).

## Corpus

- cs.CL as *primary* category, 400 papers, submitted 2024-12-01 to 2026-11-30.
- "Newest 400" would all come from a few days, so each month contributes an equal quota,
  drawn (seeded) from three random days of that month.
- `data/manifest.json` pins the paper ids. When it exists, ingestion re-downloads exactly
  those papers instead of searching again.
- Papers with fewer than 1,500 or more than 60,000 extracted words are skipped.
- References are removed; appendices that follow them are kept.
- PDFs and extracted text are not committed (size, and the authors hold the copyright).

## Chunking

- Both chunkers use 200-word windows with 40 overlap. The section-aware one never crosses a
  section boundary and merges short tails.
- Every chunk records word offsets into the document. A question stores the offsets of its
  source passage, so relevance can be judged for any chunking in the Phase 2 ablation.
- Section-heading detection is a regex heuristic; it will miss or invent some headings.

## Questions

- Generated from section-aware chunks, so the ablation may slightly favour that strategy.
  State this next to the ablation results.
- A seeded sample of chunks per document, not every chunk: train 8, dev 5, test 5, OOC 3.
  All chunks would mean tens of thousands of API calls.
- Model: `ANTHROPIC_MODEL`, default `claude-opus-5-5`, effort `low`, structured JSON output,
  server-side refusal fallback enabled. A refusal yields no questions for that chunk.
- Filters: must end in `?` with 6-45 words; no references to "the paper/passage/table N";
  no 8-word run copied from the passage; token Jaccard >= 0.8 counts as a near-duplicate.
- Test and OOC questions are deduplicated first, so a train question never displaces one.
- Hand review: **not done yet** (needs generated questions). `make review` writes 50 rows to
  `data/review_sample.csv`; after labelling, `python -m paperqa.evalset score-review`.

## Tooling

- Python 3.11 in a `uv` virtualenv. `make` is not installed on the dev machine; the README
  gives the underlying commands.
- `requirements.txt` stays free of torch so CI is fast; model dependencies will go in
  `requirements-ml.txt`.
