"""Evaluate retrieval configurations and write one results JSON per configuration.

The index holds train, dev and test documents; out-of-corpus documents are left out. Reranker
pool sizes share one scoring pass over the largest pool. Latency is measured separately, one
query at a time, on the first `--latency-queries` questions of the last split.
"""

import argparse
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from paperqa import retrieval
from paperqa.chunking import STRATEGIES, chunk_document, load_docs
from paperqa.metrics import first_relevant_rank, is_relevant, summarise
from paperqa.utils import log_config, read_json, read_jsonl, write_json

log = logging.getLogger("eval_retrieval")

DEPTH = 100
MAIN_POOL = 50
INDEXED_SPLITS = ("train", "dev", "test")


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_models(args: argparse.Namespace) -> tuple[retrieval.Embedder, retrieval.Reranker, str]:
    if args.backend == "offline":
        return retrieval.HashEmbedder(), retrieval.OverlapReranker(), "cpu"
    device = pick_device(args.device)
    return (
        retrieval.SentenceEmbedder(args.embedder, device),
        retrieval.CrossEncoderReranker(args.reranker, device),
        device,
    )


def mean_ms(fn: Callable[[Any], Any], items: Sequence[Any]) -> float:
    fn(items[0])  # warm-up, not timed
    start = time.perf_counter()
    for item in items:
        fn(item)
    return 1000 * (time.perf_counter() - start) / len(items)


def evaluate_strategy(
    strategy: str,
    chunks: list[Any],
    questions: dict[str, list[dict[str, Any]]],
    embedder: retrieval.Embedder,
    reranker: retrieval.Reranker,
    pools: Sequence[int],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    texts = [c.text for c in chunks]
    log.info("%s: indexing %d chunks", strategy, len(chunks))
    bm25 = retrieval.BM25Retriever(texts)
    dense = retrieval.DenseRetriever(embedder, texts, args.data_dir / "index")

    ranks: dict[str, dict[str, list[int | None]]] = {}
    for split, qs in questions.items():
        log.info("%s/%s: %d questions", strategy, split, len(qs))
        vectors = embedder.encode([q["question"] for q in qs], is_query=True)
        for n, (q, vector) in enumerate(zip(qs, vectors, strict=True), start=1):
            lexical = bm25.search(q["question"], DEPTH)
            semantic = dense.rank(vector, DEPTH)
            fused = retrieval.rrf([lexical, semantic], DEPTH)
            found = {"bm25": lexical, "dense": semantic, "hybrid": fused}
            if pools:
                scores = reranker.scores([(q["question"], texts[i]) for i in fused[: max(pools)]])
                for pool in pools:
                    found[f"rerank{pool}"] = retrieval.reorder(fused[:pool], scores[:pool])
            for method, ranking in found.items():
                rank = first_relevant_rank([chunks[i] for i in ranking], q)
                ranks.setdefault(method, {}).setdefault(split, []).append(rank)
            if n % 100 == 0:
                log.info("%s/%s: %d/%d", strategy, split, n, len(qs))

    sample = [q["question"] for q in list(questions.values())[-1][: args.latency_queries]]
    log.info("%s: timing %d queries", strategy, len(sample))
    latency = {
        "bm25": mean_ms(lambda q: bm25.search(q, DEPTH), sample),
        "dense": mean_ms(lambda q: dense.search(q, DEPTH), sample),
    }
    searcher = retrieval.Searcher(texts, bm25, dense, reranker, depth=DEPTH)
    latency["hybrid"] = mean_ms(lambda q: searcher.search(q, 10, "hybrid"), sample)
    for pool in pools:
        searcher.pool = pool
        latency[f"rerank{pool}"] = mean_ms(lambda q: searcher.search(q, 10, "rerank"), sample)

    unscorable = {
        split: sum(not any(is_relevant(c, q) for c in chunks) for q in qs)
        for split, qs in questions.items()
    }
    results = []
    for method, by_split in ranks.items():
        pool = int(method.removeprefix("rerank")) if method.startswith("rerank") else None
        name = (
            method if pool is None else ("rerank" if pool == MAIN_POOL else f"rerank_{method[6:]}")
        )
        if strategy != "section":
            name = f"{strategy}_{name}"
        results.append(
            {
                "name": name,
                "method": "rerank" if pool else method,
                "strategy": strategy,
                "pool": pool,
                "embedder": None if method == "bm25" else embedder.name,
                "reranker": reranker.name if pool else None,
                "n_chunks": len(chunks),
                "latency_ms": latency[method],
                "latency_queries": len(sample),
                "splits": {
                    split: {
                        "n": len(values),
                        "no_relevant_chunk": unscorable[split],
                        "metrics": summarise(values),
                        "qids": [q["qid"] for q in questions[split]],
                        "ranks": values,
                    }
                    for split, values in by_split.items()
                },
            }
        )
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--backend", choices=["st", "offline"], default="st")
    ap.add_argument("--embedder", default=retrieval.DEFAULT_EMBEDDER)
    ap.add_argument("--reranker", default=retrieval.DEFAULT_RERANKER)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--strategies", nargs="+", default=["section", "fixed"], choices=STRATEGIES)
    ap.add_argument("--pools", nargs="+", type=int, default=[10, 30, 50, 100])
    ap.add_argument("--latency-queries", type=int, default=100)
    ap.add_argument("--tag", default="", help="prefix for result names, e.g. ftemb")
    ap.add_argument("--only", nargs="+", help="write only these result names (before the tag)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    doc_split = read_json(args.data_dir / "splits.json")
    indexed = {d for split in INDEXED_SPLITS for d in doc_split[split]}
    docs = [d for d in load_docs(args.data_dir) if d["doc_id"] in indexed]
    if len(docs) != len(indexed):
        raise SystemExit(f"{len(indexed) - len(docs)} documents are missing; run ingest first")
    every = read_jsonl(args.data_dir / "questions.jsonl")
    questions = {s: [q for q in every if q["split"] == s] for s in args.splits}

    embedder, reranker, device = load_models(args)
    for strategy in args.strategies:
        chunks = [c for d in docs for c in chunk_document(d, strategy)]
        # Pool-size and reranker ablations run on the section chunks only.
        pools = args.pools if strategy == "section" else []
        for result in evaluate_strategy(
            strategy, chunks, questions, embedder, reranker, pools, args
        ):
            if args.only and result["name"] not in args.only:
                continue
            if args.tag:
                result["name"] = f"{args.tag}_{result['name']}"
            result["device"] = device
            path = args.results_dir / f"retrieval_{result['name']}.json"
            write_json(path, result)
            log_config(path, vars(args))
            last = result["splits"][args.splits[-1]]["metrics"]
            log.info("%s %s", result["name"], {k: round(v, 4) for k, v in last.items()})


if __name__ == "__main__":
    main()
