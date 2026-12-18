import random

import pytest

from paperqa import evalset, retrieval
from paperqa.smoke import build_corpus
from paperqa.training_data import (
    LeakageError,
    check_no_leakage,
    load_index_chunks,
    load_or_mine,
    sample_examples,
    split_questions,
)


@pytest.fixture()
def data_dir(tmp_path):
    build_corpus(tmp_path, 12, seed=1)
    common = ["--data-dir", str(tmp_path), "--seed", "1"]
    evalset.main(["splits", *common])
    evalset.main(["questions", "--backend", "offline", *common])
    return tmp_path


def test_negatives_exclude_positive_and_neighbours_and_stay_in_train(data_dir):
    chunks = load_index_chunks(data_dir)
    negatives = load_or_mine(data_dir, chunks, retrieval.HashEmbedder(), cache=False)
    position = {c.chunk_id: i for i, c in enumerate(chunks)}
    by_id = {c.chunk_id: c for c in chunks}
    train_docs = {
        c.doc_id for q in split_questions(data_dir, "train") for c in [by_id[q["chunk_id"]]]
    }
    questions = {q["qid"]: q for q in split_questions(data_dir, "train")}
    assert negatives
    for qid, ids in negatives.items():
        pos = position[questions[qid]["chunk_id"]]
        for chunk_id in ids:
            assert (
                abs(position[chunk_id] - pos) > 1
                or by_id[chunk_id].doc_id != by_id[questions[qid]["chunk_id"]].doc_id
            )
            assert by_id[chunk_id].doc_id in train_docs


def test_leakage_check_passes_for_train_and_rejects_held_out(data_dir):
    chunks = load_index_chunks(data_dir)
    train = split_questions(data_dir, "train")
    ids = [q["chunk_id"] for q in train]
    summary = check_no_leakage(data_dir, chunks, [q["qid"] for q in train], ids)
    assert summary["checked"] and summary["train_questions"] == len(train)
    test_q = split_questions(data_dir, "test")[0]
    with pytest.raises(LeakageError):
        check_no_leakage(data_dir, chunks, [test_q["qid"]], ids)
    with pytest.raises(LeakageError):
        check_no_leakage(data_dir, chunks, [train[0]["qid"]], [test_q["chunk_id"]])


def test_sample_examples_is_seeded_and_skips_short_pools():
    qs = [
        {"qid": "a", "question": "q", "chunk_id": "p"},
        {"qid": "b", "question": "q", "chunk_id": "p"},
    ]
    negs = {"a": ["1", "2", "3", "4", "5"], "b": ["1"]}
    one = sample_examples(qs, negs, 2, 5, random.Random(0))
    two = sample_examples(qs, negs, 2, 5, random.Random(0))
    assert one == two and [e["qid"] for e in one] == ["a"] and len(set(one[0]["neg"])) == 2
