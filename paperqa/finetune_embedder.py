"""Fine-tune the dense embedder on (question, passage, hard negative) triples.

Loss: multiple-negatives ranking over the batch's passages plus every example's hard negative
(a passage that is another example's positive is masked out). Train documents only. After each
epoch the model is scored on the dev questions against an index of the dev documents; the best
epoch is saved. The test split is never read here. Writes `<out>/` and
`<results-dir>/finetune_embedder.json`.
"""

import argparse
import logging
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

from paperqa import retrieval
from paperqa.chunking import Chunk
from paperqa.metrics import first_relevant_rank, summarise
from paperqa.training_data import (
    check_no_leakage,
    chunks_of,
    load_index_chunks,
    load_or_mine,
    sample_examples,
    seed_everything,
    split_questions,
)
from paperqa.utils import log_config, read_json, write_json

# Never download and run kernels from the hub: training only needs the stock model code.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

log = logging.getLogger("finetune_embedder")


def dev_scores(
    model: Any, dev_chunks: list[Chunk], dev_questions: list[dict[str, Any]], batch: int
) -> dict[str, float]:
    """Dense retrieval over the dev documents only (cheap enough to run every epoch)."""
    import numpy as np
    import torch

    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        passages = model.encode(
            [c.text for c in dev_chunks],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        queries = model.encode(
            [retrieval.QUERY_PREFIX + q["question"] for q in dev_questions],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
    model.train()
    ranks = [
        first_relevant_rank([dev_chunks[i] for i in retrieval.top_k(passages @ qv, 10)], q)
        for q, qv in zip(dev_questions, queries, strict=True)
    ]
    return summarise(ranks)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("models/embedder"))
    ap.add_argument("--base", default=retrieval.DEFAULT_EMBEDDER)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--scale", type=float, default=20.0, help="similarity scale (1/temperature)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument(
        "--neg-top", type=int, default=10, help="draw the negative from the top N mined"
    )
    ap.add_argument(
        "--max-train-questions", type=int, default=0, help="0 = all (use to try it out)"
    )
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup

    from paperqa.eval_retrieval import pick_device

    seed_everything(args.seed)
    device = pick_device(args.device)
    amp = device.startswith("cuda")

    chunks = load_index_chunks(args.data_dir)
    text = {c.chunk_id: c.text for c in chunks}
    splits = read_json(args.data_dir / "splits.json")
    base_embedder = retrieval.SentenceEmbedder(args.base, device)
    negatives = load_or_mine(args.data_dir, chunks, base_embedder)
    del base_embedder

    train_q = split_questions(args.data_dir, "train")
    if args.max_train_questions:
        train_q = random.Random(args.seed).sample(train_q, args.max_train_questions)
    dev_q = split_questions(args.data_dir, "dev")
    dev_chunks = chunks_of(chunks, set(splits["dev"]))

    rng = random.Random(args.seed)
    first = sample_examples(train_q, negatives, 1, args.neg_top, rng)
    leakage = check_no_leakage(
        args.data_dir,
        chunks,
        [e["qid"] for e in first],
        [x for e in first for x in (e["pos"], *e["neg"])]
        + [c for qs in negatives.values() for c in qs[: args.neg_top]],
    )
    log.info("leakage check passed: %s", leakage)

    model = SentenceTransformer(args.base, device=device)
    model.max_seq_length = args.max_len
    if args.grad_checkpoint:
        model[0].auto_model.gradient_checkpointing_enable()
    base_dev = dev_scores(model, dev_chunks, dev_q, 64)
    log.info("base model on dev: %s", {k: round(v, 4) for k, v in base_dev.items()})

    steps_per_epoch = len(first) // args.batch_size
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(
        optimiser, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def embed(texts: list[str]) -> Any:
        feats = {k: v.to(device) for k, v in model.tokenize(texts).items() if hasattr(v, "to")}
        return torch.nn.functional.normalize(model(feats)["sentence_embedding"], dim=-1)

    history: list[dict[str, Any]] = []
    curve: list[float] = []
    best = {"epoch": 0, "mrr@10": -1.0}
    model.train()
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        examples = sample_examples(train_q, negatives, 1, args.neg_top, rng)
        rng.shuffle(examples)
        losses = []
        for step in range(steps_per_epoch):
            batch = examples[step * args.batch_size : (step + 1) * args.batch_size]
            ids = [e["pos"] for e in batch] + [e["neg"][0] for e in batch]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                q = embed([retrieval.QUERY_PREFIX + e["query"] for e in batch])
                p = embed([text[i] for i in ids])
            logits = args.scale * q.float() @ p.float().T
            # A passage that is another example's positive is not a negative for this query.
            same = torch.tensor(
                [[ids[j] == b["pos"] for j in range(len(ids))] for b in batch], device=device
            )
            same &= ~torch.eye(len(batch), len(ids), dtype=torch.bool, device=device)
            logits = logits.masked_fill(same, float("-inf"))
            loss = torch.nn.functional.cross_entropy(
                logits, torch.arange(len(batch), device=device)
            )
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(float(loss))
            curve.append(losses[-1])
            if (step + 1) % 50 == 0:
                log.info(
                    "epoch %d step %d/%d loss %.4f",
                    epoch,
                    step + 1,
                    steps_per_epoch,
                    sum(losses[-50:]) / 50,
                )
        trained = time.time()
        dev = dev_scores(model, dev_chunks, dev_q, 64)
        log.info(
            "epoch %d: %.0f s training, %.0f s dev scoring",
            epoch,
            trained - started,
            time.time() - trained,
        )
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "dev": dev})
        log.info("epoch %d dev %s", epoch, {k: round(v, 4) for k, v in dev.items()})
        if dev["mrr@10"] > best["mrr@10"]:
            best = {"epoch": epoch, "mrr@10": dev["mrr@10"]}
            model.save(str(args.out))
            write_json(
                args.out / "paperqa_meta.json",
                {"query_prefix": True, "base": args.base, "run_id": uuid.uuid4().hex[:12]},
            )

    result = {
        "base": args.base,
        "out": str(args.out),
        "selected_epoch": best["epoch"],
        "dev_protocol": "dense retrieval over dev documents only, section chunks",
        "dev_base": base_dev,
        "history": history,
        "loss_curve": curve,
        "n_train_questions": len(first),
        "leakage": leakage,
        "device": device,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if amp else None,
        "train_seconds": time.time() - started,
    }
    path = args.results_dir / "finetune_embedder.json"
    write_json(path, result)
    log_config(path, vars(args))
    log.info("selected epoch %d", best["epoch"])


if __name__ == "__main__":
    main()
