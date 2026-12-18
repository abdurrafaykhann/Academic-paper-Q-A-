"""Training data for the fine-tuning scripts: hard-negative mining and the leakage check.

Only train documents and train questions are used. Hard negatives for a question come from BM25
and the base embedder, searched over train chunks only; the question's own chunk, every chunk
that counts as relevant for it, and the chunks next to those are excluded.
"""

import argparse
import logging
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from paperqa import retrieval
from paperqa.chunking import Chunk, chunk_document, load_docs
from paperqa.metrics import is_relevant
from paperqa.utils import log_config, read_json, read_jsonl, write_json

log = logging.getLogger("training_data")

INDEXED_SPLITS = ("train", "dev", "test")
HELD_OUT = ("dev", "test", "ooc")
DEPTH = 20  # mined candidates kept per question
PER_SOURCE = 40  # BM25 and dense results looked at before filtering


class LeakageError(AssertionError):
    pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_index_chunks(data_dir: Path) -> list[Chunk]:
    """Section chunks of train, dev and test documents, in the order eval_retrieval indexes them."""
    splits = read_json(data_dir / "splits.json")
    indexed = {d for s in INDEXED_SPLITS for d in splits[s]}
    docs = [d for d in load_docs(data_dir) if d["doc_id"] in indexed]
    return [c for d in docs for c in chunk_document(d, "section")]


def split_questions(data_dir: Path, split: str) -> list[dict[str, Any]]:
    return [
        q
        for q in read_jsonl(data_dir / "questions.jsonl")
        if q["split"] == split and q["answerable"]
    ]


def chunks_of(chunks: Sequence[Chunk], docs: set[str]) -> list[Chunk]:
    return [c for c in chunks if c.doc_id in docs]


def mine(
    chunks: Sequence[Chunk],
    questions: Sequence[dict[str, Any]],
    embedder: retrieval.Embedder,
    vectors: np.ndarray | None = None,
) -> dict[str, list[str]]:
    """Ranked hard-negative chunk ids per question qid. `chunks` must be the train chunks only."""
    texts = [c.text for c in chunks]
    if vectors is None:
        vectors = embedder.encode(texts, is_query=False)
    bm25 = retrieval.BM25Retriever(texts)
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id, []).append(i)
    query_vectors = embedder.encode([q["question"] for q in questions], is_query=True)

    out: dict[str, list[str]] = {}
    for n, (q, qv) in enumerate(zip(questions, query_vectors, strict=True), start=1):
        excluded: set[int] = set()
        for i in by_doc.get(q["doc_id"], []):
            if chunks[i].chunk_id == q["chunk_id"] or is_relevant(chunks[i], q):
                excluded.update((i - 1, i, i + 1))
        lexical = bm25.search(q["question"], PER_SOURCE)
        semantic = retrieval.top_k(vectors @ qv, PER_SOURCE)
        merged: list[int] = []
        for a, b in zip(lexical, semantic, strict=True):
            for i in (a, b):
                if i not in excluded and i not in merged:
                    merged.append(i)
        out[q["qid"]] = [chunks[i].chunk_id for i in merged[:DEPTH]]
        if n % 500 == 0:
            log.info("mined %d/%d", n, len(questions))
    return out


def sample_examples(
    questions: Sequence[dict[str, Any]],
    negatives: dict[str, list[str]],
    n_neg: int,
    top: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """One example per question with `n_neg` distinct negatives drawn from its `top` best."""
    out = []
    for q in questions:
        pool = negatives.get(q["qid"], [])[:top]
        if len(pool) < n_neg:
            continue
        out.append(
            {
                "qid": q["qid"],
                "query": q["question"],
                "pos": q["chunk_id"],
                "neg": rng.sample(pool, n_neg),
            }
        )
    return out


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def check_no_leakage(
    data_dir: Path,
    chunks: Sequence[Chunk],
    used_qids: Sequence[str],
    used_chunk_ids: Sequence[str],
) -> dict[str, Any]:
    """Raise LeakageError unless training used only train questions and train-document chunks."""
    splits = read_json(data_dir / "splits.json")
    train_docs = set(splits["train"])
    questions = read_jsonl(data_dir / "questions.jsonl")
    by_qid = {q["qid"]: q for q in questions}
    chunk_by_id = {c.chunk_id: c for c in chunks}

    bad = [q for q in set(used_qids) if by_qid[q]["split"] != "train"]
    if bad:
        raise LeakageError(f"{len(bad)} training questions are not in the train split: {bad[:3]}")
    foreign = {chunk_by_id[c].doc_id for c in set(used_chunk_ids)} - train_docs
    if foreign:
        raise LeakageError(f"training chunks come from non-train documents: {sorted(foreign)[:3]}")
    held_questions = {_norm(q["question"]) for q in questions if q["split"] in HELD_OUT}
    same = [q for q in set(used_qids) if _norm(by_qid[q]["question"]) in held_questions]
    if same:
        raise LeakageError(f"{len(same)} training questions also appear in a held-out split")
    held_sources = {
        _norm(chunk_by_id[q["chunk_id"]].text)
        for q in questions
        if q["split"] in ("dev", "test") and q["chunk_id"] in chunk_by_id
    }
    copies = [c for c in set(used_chunk_ids) if _norm(chunk_by_id[c].text) in held_sources]
    if copies:
        raise LeakageError(f"{len(copies)} training chunks have the text of a dev/test source")
    return {
        "checked": True,
        "train_questions": len(set(used_qids)),
        "train_chunks": len(set(used_chunk_ids)),
        "train_documents": len(train_docs),
    }


def load_or_mine(
    data_dir: Path, chunks: Sequence[Chunk], embedder: retrieval.Embedder, cache: bool = True
) -> dict[str, list[str]]:
    """Mined negatives for all train questions, cached in data/training/negatives.json."""
    path = data_dir / "training" / "negatives.json"
    if path.exists():
        cached = read_json(path)
        if cached["embedder"] == embedder.name:
            return cached["negatives"]
    train_docs = set(read_json(data_dir / "splits.json")["train"])
    train_chunks = chunks_of(chunks, train_docs)
    vectors = None
    if cache:  # reuse the embedding cache of the full index, then keep the train rows
        full = retrieval.DenseRetriever(
            embedder, [c.text for c in chunks], data_dir / "index"
        ).vectors
        vectors = full[[i for i, c in enumerate(chunks) if c.doc_id in train_docs]]
    negatives = mine(train_chunks, split_questions(data_dir, "train"), embedder, vectors)
    write_json(path, {"embedder": embedder.name, "depth": DEPTH, "negatives": negatives})
    return negatives


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Mine hard negatives for the train questions.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--embedder", default=retrieval.DEFAULT_EMBEDDER)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", choices=["st", "offline"], default="st")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    seed_everything(args.seed)
    chunks = load_index_chunks(args.data_dir)
    if args.backend == "offline":
        embedder: retrieval.Embedder = retrieval.HashEmbedder()
    else:
        from paperqa.eval_retrieval import pick_device

        embedder = retrieval.SentenceEmbedder(args.embedder, pick_device(args.device))
    negatives = load_or_mine(args.data_dir, chunks, embedder, cache=args.backend != "offline")
    log_config(args.data_dir / "training" / "negatives.json", vars(args))
    log.info("negatives for %d questions", len(negatives))


if __name__ == "__main__":
    main()
