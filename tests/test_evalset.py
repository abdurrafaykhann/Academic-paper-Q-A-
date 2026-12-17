import pytest

from paperqa import evalset
from paperqa.chunking import chunk_document
from paperqa.smoke import build_corpus
from paperqa.utils import read_json, read_jsonl


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    build_corpus(data_dir, 20, seed=1)
    common = ["--data-dir", str(data_dir)]
    evalset.main(["splits", *common])
    evalset.main(["questions", "--backend", "offline", *common])
    return data_dir, read_json(data_dir / "splits.json"), read_jsonl(data_dir / "questions.jsonl")


def test_split_fractions_and_disjointness():
    splits = evalset.make_splits([f"d{i}" for i in range(400)], seed=13)
    sizes = {k: len(v) for k, v in splits.items()}
    assert sizes == {"train": 240, "dev": 40, "test": 80, "ooc": 40}
    assert len(set().union(*map(set, splits.values()))) == 400
    assert splits == evalset.make_splits([f"d{i}" for i in range(399, -1, -1)], seed=13)


def test_no_train_chunk_is_a_test_question_source(built):
    data_dir, splits, questions = built
    train_chunks = {
        c.chunk_id
        for d in splits["train"]
        for c in chunk_document(read_json(data_dir / "docs" / f"{d}.json"), "section")
    }
    test = [q for q in questions if q["split"] == "test"]
    assert test
    assert not train_chunks & {q["chunk_id"] for q in test}
    evalset.assert_no_leakage(questions, splits)


def test_leakage_is_detected(built):
    _, splits, questions = built
    train_q = next(q for q in questions if q["split"] == "train")
    with pytest.raises(ValueError):
        evalset.assert_no_leakage([{**train_q, "split": "test"}], splits)
    with pytest.raises(ValueError):
        evalset.assert_no_leakage([], {"train": ["x"], "test": ["x"]})


def test_ooc_questions_are_unanswerable(built):
    _, _, questions = built
    assert all(q["answerable"] == (q["split"] != "ooc") for q in questions)


def test_rejection_filters():
    passage = "we train the encoder with a contrastive loss on mined hard negative pairs"
    meta = "What loss does the paper use for the encoder?"
    assert evalset.rejection_reason(meta, passage) == "meta_reference"
    copied = "Is it true we train the encoder with a contrastive loss on mined hard data?"
    assert evalset.rejection_reason(copied, passage) == "copied"
    assert evalset.rejection_reason("Too short?", passage) == "malformed"
    good = "Which objective optimises the sentence encoder in this negative-mining setup?"
    assert evalset.rejection_reason(good, passage) is None


def test_near_duplicates_are_rejected():
    dedup = evalset.Deduplicator()
    assert dedup.add("How does BM25 compare with dense retrieval on legal documents?")
    assert not dedup.add("How does BM25 compare with dense retrieval on the legal documents?")
    assert dedup.add("Which optimiser is used to fine-tune the reranking model?")


def test_review_requires_complete_labels(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text("qid,pass (y/n)\na,y\nb,n\n", encoding="utf-8")
    assert evalset.score_review(path, "tester")["pass_rate"] == 0.5
    path.write_text("qid,pass (y/n)\na,\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        evalset.score_review(path, "tester")
