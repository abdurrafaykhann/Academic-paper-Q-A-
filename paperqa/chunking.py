"""Fixed-size and section-aware chunkers over a document's word stream.

Both strategies record `start_word`/`end_word` offsets into the same stream, so a question
written from one chunking can be scored against any other.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from paperqa.utils import read_json

STRATEGIES = ("fixed", "section")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    page: int | None
    start_word: int
    end_word: int  # exclusive
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _windows(start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Overlapping windows over [start, end). A short tail is merged into the last window."""
    spans = []
    step = size - overlap
    pos = start
    while pos < end:
        stop = min(pos + size, end)
        if stop < end and end - (pos + step) < overlap + step // 4:
            stop = end
        spans.append((pos, stop))
        if stop == end:
            break
        pos += step
    return spans


def chunk_document(
    doc: dict[str, Any], strategy: str = "section", size: int = 200, overlap: int = 40
) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    words: list[str] = []
    meta: list[tuple[str, int | None]] = []
    for block in doc["blocks"]:
        tokens = block["text"].split()
        words.extend(tokens)
        meta.extend([(block["section"], block.get("page"))] * len(tokens))

    if strategy == "fixed":
        spans = _windows(0, len(words), size, overlap)
    else:
        spans, start = [], 0
        for i in range(1, len(words) + 1):
            if i == len(words) or meta[i][0] != meta[start][0]:
                spans.extend(_windows(start, i, size, overlap))
                start = i

    return [
        Chunk(
            chunk_id=f"{doc['doc_id']}::{strategy}{size}::{n}",
            doc_id=doc["doc_id"],
            section=meta[a][0],
            page=meta[a][1],
            start_word=a,
            end_word=b,
            text=" ".join(words[a:b]),
        )
        for n, (a, b) in enumerate(spans)
    ]


def load_docs(data_dir: Path) -> list[dict[str, Any]]:
    return [read_json(p) for p in sorted((data_dir / "docs").glob("*.json"))]
