from paperqa.fixtures import page_texts
from paperqa.ingest import heading_of, to_blocks


def test_heading_detection():
    assert heading_of("1 Introduction") == "Introduction"
    assert heading_of("3.2Model Architecture") == "Model Architecture"
    assert heading_of("A Additional Experiments") == "Additional Experiments"
    assert heading_of("Abstract") == "Abstract"
    assert heading_of("A model is trained on the data") is None
    assert heading_of("12 87.4 91.2 Ours") is None
    assert heading_of("2 We then compare the results,") is None


def test_cleaning_removes_headers_page_numbers_and_references():
    blocks = to_blocks(page_texts(0))
    text = " ".join(b["text"] for b in blocks)
    assert "Synthetic Workshop" not in text
    assert "Unrelated reference" not in text
    assert {"Abstract", "Introduction", "Method", "Results"} <= {b["section"] for b in blocks}
    assert {b["page"] for b in blocks} == {1, 2, 3}


def test_appendix_after_references_is_kept():
    blocks = to_blocks(["1 Introduction\nalpha\nReferences\nDoe 2020\nAppendix\nextra detail"])
    assert [b["text"] for b in blocks] == ["alpha", "extra detail"]


def test_dehyphenation_and_bad_characters():
    assert to_blocks(["the evalu-\nation\ud835"])[0]["text"] == "the evaluation"
