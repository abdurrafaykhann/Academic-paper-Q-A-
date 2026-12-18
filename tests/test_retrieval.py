import math

import pytest

from paperqa import report, retrieval
from paperqa.chunking import Chunk
from paperqa.metrics import first_relevant_rank, is_relevant, summarise

TEXTS = [
    "transformers use attention to model long sequences",
    "bananas and apples are common fruit",
    "the retrieval system ranks passages for a question",
]


def chunk(doc_id: str, start: int, end: int) -> Chunk:
    return Chunk(f"{doc_id}::{start}", doc_id, "s", 1, start, end, "text")


def test_relevance_needs_same_document_and_half_the_span():
    q = {"doc_id": "a", "start_word": 100, "end_word": 200}
    assert is_relevant(chunk("a", 150, 350), q)
    assert not is_relevant(chunk("a", 151, 350), q)
    assert not is_relevant(chunk("b", 100, 200), q)
    assert first_relevant_rank([chunk("b", 0, 9), chunk("a", 0, 200)], q) == 2
    assert first_relevant_rank([chunk("b", 0, 9)], q) is None


def test_summarise():
    out = summarise([1, 3, None, 12])
    assert out["recall@1"] == 0.25
    assert out["recall@5"] == 0.5
    assert out["recall@10"] == 0.5
    assert out["mrr@10"] == pytest.approx((1 + 1 / 3) / 4)
    assert out["ndcg@10"] == pytest.approx((1 + 1 / math.log2(4)) / 4)


def test_rrf_prefers_items_ranked_by_both():
    assert retrieval.rrf([[1, 2, 3], [2, 4, 1]], 3) == [2, 1, 4]


def test_searcher_modes_find_the_matching_passage(tmp_path):
    bm25 = retrieval.BM25Retriever(TEXTS)
    dense = retrieval.DenseRetriever(retrieval.HashEmbedder(), TEXTS, tmp_path)
    searcher = retrieval.Searcher(TEXTS, bm25, dense, retrieval.OverlapReranker())
    for mode in ("bm25", "dense", "hybrid", "rerank"):
        assert searcher.search("how does attention model sequences", 1, mode) == [0]
    assert len(list(tmp_path.glob("*.npy"))) == 1
    cached = retrieval.DenseRetriever(retrieval.HashEmbedder(), TEXTS, tmp_path)
    assert (cached.vectors == dense.vectors).all()


def test_paired_interval_and_not_run_rows():
    base = {"qids": ["a::1", "b::1"], "ranks": [None, 1]}
    other = {"qids": ["a::1", "b::1"], "ranks": [1, 1]}
    point, low, high = report.paired_interval(base, other, k=1)
    assert point == 0.5 and 0.0 <= low <= point <= high <= 1.0
    assert "| BM25 | not run |" in report.render({})
