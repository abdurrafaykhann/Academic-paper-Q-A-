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
- Provider: the brief names the Anthropic API, but no Anthropic key was available, so questions
  come from the Gemini and Groq free tiers (`--backend free`, default). Order:
  gemini-3.5-flash-lite, gemini-3.1-flash-lite, then Groq gpt-oss-120b, gpt-oss-20b, qwen3.8-27b.
  Each question records the model that wrote it. `--backend anthropic` still works.
- 6 passages per request to fit daily request limits. Test, OOC and dev chunks go first; if
  quotas run out, the run logs what is pending and a rerun resumes from the cache.
- Only public arXiv text is sent to these APIs.
- Filters: must end in `?` with 6-45 words; no references to "the paper/passage/table N";
  no 8-word run copied from the passage; token Jaccard >= 0.8 counts as a near-duplicate.
- Test and OOC questions are deduplicated first, so a train question never displaces one.
- A first live trial showed some under-specified questions (mostly from gpt-oss), so the
  prompt now requires the research problem or domain in every question.
- Run of 2026-12-17 (counts from `data/questions.config.json` and `data/questions.jsonl`): 5,902
  questions kept from 2,568 chunks (train 4,285, dev 444, test 926, OOC 247). Rejected: 309
  copied, 210 meta-references, 2 near-duplicates. No chunks left pending.
- Models actually used: gemini-3.5-flash-lite wrote 3,701 and, after it hit its quota,
  gemini-3.1-flash-lite wrote 2,201. No Groq model was needed. The two models are not balanced
  across splits.
- **No human hand review.** The brief asks for one; the project owner asked Claude to label
  instead. On 2026-12-17 Claude Sonnet 5.5 labelled 50 random questions: 42 passed (84%), from
  `results/question_review.json`. A question passed if its passage answers it and it makes sense
  to someone who has not seen that passage. Treat this as weaker than a human check: a model is
  judging model-written questions.
- The 8 failures: 6 do not say enough to identify the study or method, 1 is circularly worded and
  1 rests on a premise the passage does not support. Such questions cannot be retrieved reliably,
  so they will lower retrieval scores for every system. The set was not filtered afterwards.
- To replace this with a human review, relabel `data/review_sample.csv`, then run
  `python -m paperqa.evalset score-review --reviewer human`.

## Tooling

- Python 3.11 in a `uv` virtualenv. `make` is not installed on the dev machine; the README
  gives the underlying commands.
- `requirements.txt` stays free of torch so CI is fast; model dependencies will go in
  `requirements-ml.txt`.

## Phase 2: retrieval

- Relevant means the retrieved chunk is in the source document and covers at least half of the
  source span. recall@k is a hit rate; nDCG uses a single ideal item.
- The index text is the chunk body only (no title prefix). The index holds train, dev and test
  documents; out-of-corpus documents are excluded. Models: BM25 (rank-bm25), `BAAI/bge-small-en-v1.5`
  with its query prefix, RRF with k=60 over depth 100, `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Rerank pool 50 was fixed before looking at results; the pool ablation (10/30/50/100) shows
  30 to 100 are within noise on recall.
- The questions were generated from section chunks, so section chunking is favoured over fixed
  chunks in the chunking ablation. Read that comparison with this bias in mind.
- 650 of 22,075 section chunks (3%) have under 20 words; the chunker was not changed because
  question chunk ids refer to it.
- Latency is the mean of 100 queries, one at a time, after scoring, on an MX550 (2 GB). The
  laptop slept repeatedly during the run, so treat absolute numbers as rough. The ordering is
  consistent across methods. BM25 is slow because rank-bm25 scores in pure Python.
- Finding: BM25 alone (recall@1 0.569) is about as good as hybrid + reranker (0.564), and hybrid
  is worse than BM25 because the dense retriever is weak (0.363). Fine-tuning in Phase 3 targets
  exactly this gap. The offline smoke run scores 0 for section chunks by design of its fixture.
