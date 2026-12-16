import pytest

from paperqa.chunking import chunk_document


def make_doc(*lengths):
    blocks, n = [], 0
    for i, length in enumerate(lengths):
        text = " ".join(f"w{n + j}" for j in range(length))
        blocks.append({"page": i + 1, "section": f"S{i}", "text": text})
        n += length
    return {"doc_id": "d1", "blocks": blocks}


def test_fixed_windows_overlap_and_cover_everything():
    chunks = chunk_document(make_doc(500), "fixed", size=200, overlap=40)
    assert [(c.start_word, c.end_word) for c in chunks] == [(0, 200), (160, 360), (320, 500)]
    assert chunks[1].text.split()[0] == "w160"


def test_section_chunks_never_cross_sections():
    chunks = chunk_document(make_doc(250, 90), "section")
    assert [c.section for c in chunks] == ["S0", "S0", "S1"]
    assert chunks[-1].start_word == 250
    assert chunks[-1].page == 2


def test_short_tail_is_merged():
    chunks = chunk_document(make_doc(210), "fixed")
    assert [(c.start_word, c.end_word) for c in chunks] == [(0, 210)]


def test_bad_arguments():
    with pytest.raises(ValueError):
        chunk_document(make_doc(10), "semantic")
    with pytest.raises(ValueError):
        chunk_document(make_doc(10), "fixed", size=10, overlap=10)
