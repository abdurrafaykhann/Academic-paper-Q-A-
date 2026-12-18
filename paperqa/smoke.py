"""Run the whole pipeline built so far on the offline fixture."""

import argparse
import tempfile
from pathlib import Path

from paperqa import eval_retrieval, evalset, report
from paperqa.fixtures import page_texts
from paperqa.ingest import to_blocks
from paperqa.utils import read_jsonl, write_json


def build_corpus(data_dir: Path, n_docs: int, seed: int) -> None:
    for i in range(n_docs):
        doc_id = f"smoke-{i:03d}"
        doc = {
            "doc_id": doc_id,
            "title": f"Synthetic Paper {i}",
            "blocks": to_blocks(page_texts(i, seed)),
        }
        write_json(data_dir / "docs" / f"{doc_id}.json", doc)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        build_corpus(data_dir, 10, args.seed)
        common = ["--data-dir", str(data_dir), "--seed", str(args.seed)]
        evalset.main(["splits", *common])
        evalset.main(["questions", "--backend", "offline", *common])
        questions = read_jsonl(data_dir / "questions.jsonl")
        assert {q["split"] for q in questions} == set(evalset.SPLIT_FRACTIONS)
        results = data_dir / "results"
        out = ["--results-dir", str(results)]
        eval_retrieval.main(["--backend", "offline", "--latency-queries", "3", *common, *out])
        report.main(out)
        assert "rerank" in report.load_results(results)
        print(f"smoke OK: {len(questions)} questions")


if __name__ == "__main__":
    main()
