"""Retrieval metrics for questions with one source passage.

A retrieved chunk is relevant when it comes from the source document and covers at least half of
the source word span. Overlapping chunks can both qualify, but they answer the same question, so
only the first relevant rank counts: recall@k is a hit rate and nDCG has a single ideal item.
"""

import math
from collections.abc import Sequence
from typing import Any

from paperqa.chunking import Chunk

MIN_COVERAGE = 0.5


def is_relevant(chunk: Chunk, question: dict[str, Any]) -> bool:
    if chunk.doc_id != question["doc_id"]:
        return False
    start, end = question["start_word"], question["end_word"]
    covered = min(chunk.end_word, end) - max(chunk.start_word, start)
    return covered >= MIN_COVERAGE * (end - start)


def first_relevant_rank(ranked: Sequence[Chunk], question: dict[str, Any]) -> int | None:
    """1-based rank of the first relevant chunk, or None."""
    for rank, chunk in enumerate(ranked, start=1):
        if is_relevant(chunk, question):
            return rank
    return None


def summarise(ranks: Sequence[int | None]) -> dict[str, float]:
    if not ranks:
        raise ValueError("no queries to score")
    n = len(ranks)
    out = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in (1, 5, 10)}
    out["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    out["ndcg@10"] = sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= 10) / n
    return out
