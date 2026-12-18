"""BM25, dense and hybrid retrieval, plus cross-encoder reranking.

Every ranking is a list of chunk indices, best first. torch and sentence-transformers are
imported only when a real model is loaded; the offline classes need numpy alone.
"""

import hashlib
import json
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Recommended by the bge model card for short query to passage retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def top_k(scores: np.ndarray, k: int) -> list[int]:
    """Indices of the k highest scores; ties are broken by index so runs are repeatable."""
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in best[np.lexsort((best, -scores[best]))]]


def rrf(rankings: Sequence[Sequence[int]], k: int, c: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


class BM25Retriever:
    def __init__(self, texts: Sequence[str]) -> None:
        self.index = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int) -> list[int]:
        return top_k(self.index.get_scores(tokenize(query)), k)


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        """L2-normalised float32 rows."""
        ...


class SentenceEmbedder:
    """A sentence-transformers model by hub name or local folder.

    A folder written by finetune_embedder holds `paperqa_meta.json`: it says whether queries get
    the bge prefix and gives a run id, so a retrained model never reuses another run's cached
    embeddings.
    """

    def __init__(self, name: str, device: str, batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer

        meta_path = Path(name) / "paperqa_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.name = f"{name}#{meta['run_id']}" if "run_id" in meta else name
        self.use_prefix = meta.get("query_prefix", "bge" in name.lower())
        self.batch_size = batch_size
        self.model = SentenceTransformer(name, device=device)
        if device.startswith("cuda"):
            self.model.half()

    def encode(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        prefix = QUERY_PREFIX if is_query and self.use_prefix else ""
        vectors = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


class HashEmbedder:
    """Offline stand-in: hashed bag of words. Only for tests and the smoke run."""

    name = "offline-hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class DenseRetriever:
    def __init__(
        self, embedder: Embedder, texts: Sequence[str], cache_dir: Path | None = None
    ) -> None:
        self.embedder = embedder
        path = None
        if cache_dir is not None:
            digest = hashlib.sha256("\x00".join([embedder.name, *texts]).encode()).hexdigest()
            path = cache_dir / f"{digest[:20]}.npy"
        if path is not None and path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = embedder.encode(texts, is_query=False)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.vectors)

    def rank(self, query_vector: np.ndarray, k: int) -> list[int]:
        return top_k(self.vectors @ query_vector, k)

    def search(self, query: str, k: int) -> list[int]:
        return self.rank(self.embedder.encode([query], is_query=True)[0], k)


class Reranker(Protocol):
    name: str

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, name: str, device: str, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder

        self.name = name
        self.batch_size = batch_size
        self.model: Any = CrossEncoder(name, device=device, max_length=512)
        if device.startswith("cuda"):
            self.model.model.half()

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        out = self.model.predict(list(pairs), batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in out]


class OverlapReranker:
    """Offline stand-in: share of query tokens found in the passage."""

    name = "offline-overlap"

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        out = []
        for query, text in pairs:
            q = set(tokenize(query))
            out.append(len(q & set(tokenize(text))) / max(len(q), 1))
        return out


def reorder(candidates: Sequence[int], scores: Sequence[float]) -> list[int]:
    """Candidates by descending score; ties keep the retriever's order."""
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
    return [candidates[i] for i in order]


class Searcher:
    """One query in, ranked chunk indices out."""

    def __init__(
        self,
        texts: Sequence[str],
        bm25: BM25Retriever,
        dense: DenseRetriever,
        reranker: Reranker | None = None,
        pool: int = 50,
        depth: int = 100,
    ) -> None:
        self.texts = texts
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.pool = pool
        self.depth = depth

    def search(self, query: str, k: int = 10, mode: str = "rerank") -> list[int]:
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "dense":
            return self.dense.search(query, k)
        rankings = [self.bm25.search(query, self.depth), self.dense.search(query, self.depth)]
        if mode == "hybrid":
            return rrf(rankings, k)
        if mode != "rerank" or self.reranker is None:
            raise ValueError(f"cannot search with mode {mode!r}")
        candidates = rrf(rankings, self.pool)
        scores = self.reranker.scores([(query, self.texts[i]) for i in candidates])
        return reorder(candidates, scores)[:k]
