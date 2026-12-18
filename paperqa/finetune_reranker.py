"""Fine-tune the cross-encoder reranker on question-passage pairs (1 positive : 4 negatives).

Binary cross-entropy on the relevance logit. Negatives are mined hard negatives from train
documents only. After each epoch the model reranks BM25's top 30 for the dev questions over an
index of the dev documents; the best epoch is saved. The test split is never read here.
"""

import argparse
import logging
import os
import random
import time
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

log = logging.getLogger("finetune_reranker")

DEV_POOL = 30


def dev_scores(
    model: Any,
    tokenizer: Any,
    dev_chunks: list[Chunk],
    dev_questions: list[dict[str, Any]],
    candidates: list[list[int]],
    device: str,
    max_len: int,
) -> dict[str, float]:
    import torch

    model.eval()
    ranks = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for q, cand in zip(dev_questions, candidates, strict=True):
            enc = tokenizer(
                [q["question"]] * len(cand),
                [dev_chunks[i].text for i in cand],
                truncation="only_second",
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            scores = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            ordered = retrieval.reorder(cand, scores)
            ranks.append(first_relevant_rank([dev_chunks[i] for i in ordered], q))
    model.train()
    return summarise(ranks)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("models/reranker"))
    ap.add_argument("--base", default=retrieval.DEFAULT_RERANKER)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--negatives-per-positive", type=int, default=4)
    ap.add_argument("--neg-top", type=int, default=20, help="draw negatives from the top N mined")
    ap.add_argument(
        "--max-train-questions", type=int, default=0, help="0 = all (use to try it out)"
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    from paperqa.eval_retrieval import pick_device

    seed_everything(args.seed)
    device = pick_device(args.device)
    amp = device.startswith("cuda")

    chunks = load_index_chunks(args.data_dir)
    text = {c.chunk_id: c.text for c in chunks}
    splits = read_json(args.data_dir / "splits.json")
    mined = args.data_dir / "training" / "negatives.json"
    if mined.exists():  # mined once with the base embedder; no embedder needed here
        negatives = read_json(mined)["negatives"]
    else:
        embedder = retrieval.SentenceEmbedder(retrieval.DEFAULT_EMBEDDER, device)
        negatives = load_or_mine(args.data_dir, chunks, embedder)

    train_q = split_questions(args.data_dir, "train")
    if args.max_train_questions:
        train_q = random.Random(args.seed).sample(train_q, args.max_train_questions)
    dev_q = split_questions(args.data_dir, "dev")
    dev_chunks = chunks_of(chunks, set(splits["dev"]))
    bm25 = retrieval.BM25Retriever([c.text for c in dev_chunks])
    candidates = [bm25.search(q["question"], DEV_POOL) for q in dev_q]

    rng = random.Random(args.seed)
    n_neg = args.negatives_per_positive
    first = sample_examples(train_q, negatives, n_neg, args.neg_top, rng)
    leakage = check_no_leakage(
        args.data_dir,
        chunks,
        [e["qid"] for e in first],
        [x for e in first for x in (e["pos"], *e["neg"])],
    )
    log.info("leakage check passed: %s", leakage)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1).to(device)
    base_dev = dev_scores(model, tokenizer, dev_chunks, dev_q, candidates, device, args.max_len)
    log.info("base model on dev: %s", {k: round(v, 4) for k, v in base_dev.items()})

    pairs_per_epoch = len(first) * (n_neg + 1)
    steps_per_epoch = pairs_per_epoch // args.batch_size
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(
        optimiser, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history: list[dict[str, Any]] = []
    curve: list[float] = []
    best = {"epoch": 0, "mrr@10": -1.0}
    model.train()
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        examples = sample_examples(train_q, negatives, n_neg, args.neg_top, rng)
        pairs = [(e["query"], e["pos"], 1.0) for e in examples] + [
            (e["query"], neg, 0.0) for e in examples for neg in e["neg"]
        ]
        rng.shuffle(pairs)
        losses = []
        for step in range(steps_per_epoch):
            batch = pairs[step * args.batch_size : (step + 1) * args.batch_size]
            enc = tokenizer(
                [b[0] for b in batch],
                [text[b[1]] for b in batch],
                truncation="only_second",
                max_length=args.max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor([b[2] for b in batch], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(**enc).logits.squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            losses.append(float(loss))
            curve.append(losses[-1])
            if (step + 1) % 100 == 0:
                log.info(
                    "epoch %d step %d/%d loss %.4f",
                    epoch,
                    step + 1,
                    steps_per_epoch,
                    sum(losses[-100:]) / 100,
                )
        dev = dev_scores(model, tokenizer, dev_chunks, dev_q, candidates, device, args.max_len)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "dev": dev})
        log.info("epoch %d dev %s", epoch, {k: round(v, 4) for k, v in dev.items()})
        if dev["mrr@10"] > best["mrr@10"]:
            best = {"epoch": epoch, "mrr@10": dev["mrr@10"]}
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)

    result = {
        "base": args.base,
        "out": str(args.out),
        "selected_epoch": best["epoch"],
        "dev_protocol": f"rerank BM25 top {DEV_POOL} over dev documents only, section chunks",
        "dev_base": base_dev,
        "history": history,
        "loss_curve": curve,
        "n_train_questions": len(first),
        "n_train_pairs": pairs_per_epoch,
        "leakage": leakage,
        "device": device,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if amp else None,
        "train_seconds": time.time() - started,
    }
    path = args.results_dir / "finetune_reranker.json"
    write_json(path, result)
    log_config(path, vars(args))
    log.info("selected epoch %d", best["epoch"])


if __name__ == "__main__":
    main()
