"""Fetch arXiv papers, extract their text and clean it into page/section blocks."""

import argparse
import calendar
import logging
import random
import re
import time
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from paperqa.utils import log_config, read_json, write_json

log = logging.getLogger("paperqa.ingest")

USER_AGENT = "paperqa-portfolio/0.1"
MIN_WORDS = 1500
MAX_WORDS = 60_000

_KNOWN = (
    "abstract|introduction|related work|background|preliminaries|method|methods|methodology|"
    "approach|experiments|experimental setup|results|evaluation|analysis|discussion|"
    "limitations|conclusion|conclusions|future work|acknowledg(?:e)?ments?|references|"
    "bibliography|appendix|appendices"
)
_UNNUMBERED = re.compile(rf"^({_KNOWN})\s*[.:]?$", re.IGNORECASE)
_NUMBERED = re.compile(r"^(?:[1-9]|1[0-2])(?:\.\d{1,2}){0,2}\.?\s*([A-Z][A-Za-z].{0,70})$")
_LETTERED = re.compile(r"^[A-H](?:\.\d{1,2})?\.?\s+([A-Z][A-Za-z].{0,70})$")
_MINOR = set("a an and as at by for from in of on or the to via vs with".split())
_PAGE_NUMBER = re.compile(r"^(?:page\s*)?\d{1,3}(?:\s*(?:/|of)\s*\d{1,3})?$", re.IGNORECASE)
_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}")


def heading_of(line: str) -> str | None:
    """Return the section title if `line` looks like a heading, else None."""
    line = line.strip()
    if m := _UNNUMBERED.match(line):
        return m.group(1).title()
    numbered = _NUMBERED.match(line)
    lettered = None if numbered else _LETTERED.match(line)
    m = numbered or lettered
    if not m:
        return None
    title = m.group(1).strip()
    words = title.split()
    if len(words) > 10 or title[-1] in ".,;:-" or any(c.isdigit() for c in words[0]):
        return None
    letters = sum(c.isalpha() or c.isspace() for c in title)
    if letters / len(title) < 0.85:
        return None
    # "A Survey of ..." is a heading, "A model is trained on" is prose.
    if lettered and any(w[0].islower() and w not in _MINOR for w in words):
        return None
    return title


def _margin_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_running_lines(pages: list[list[str]], margin: int = 3) -> list[list[str]]:
    """Drop headers, footers, page numbers and arXiv stamps."""
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_margin_key(x) for x in lines[:margin] + lines[-margin:]})
    threshold = max(3, len(pages) // 2)
    repeated = {key for key, n in counts.items() if n >= threshold and key}
    cleaned = []
    for lines in pages:
        kept = []
        for i, line in enumerate(lines):
            in_margin = i < margin or i >= len(lines) - margin
            if in_margin and (_margin_key(line) in repeated or _PAGE_NUMBER.match(line.strip())):
                continue
            if _STAMP.match(line.strip()):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def _join_lines(lines: list[str]) -> str:
    text = "\n".join(lines)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def to_blocks(page_texts: list[str]) -> list[dict[str, Any]]:
    """Turn raw page texts into cleaned {page, section, text} blocks without references."""
    # Lone surrogates and control characters from broken PDF fonts cannot be written as UTF-8.
    page_texts = [t.encode("utf-8", "ignore").decode("utf-8").replace("\0", "") for t in page_texts]
    pages = strip_running_lines([[x for x in t.splitlines() if x.strip()] for t in page_texts])
    blocks: list[dict[str, Any]] = []
    section, buffer, in_refs = "Front matter", [], False
    page_no = 1

    def flush() -> None:
        if text := _join_lines(buffer):
            blocks.append({"page": page_no, "section": section, "text": text})
        buffer.clear()

    for page_no, lines in enumerate(pages, start=1):  # noqa: B007 - flush() reads page_no
        for line in lines:
            title = heading_of(line)
            if title and title.lower() in {"references", "bibliography"}:
                flush()
                in_refs = True
                continue
            if in_refs:
                # Appendices often follow the references; resume there.
                if title and (title.lower().startswith("append") or _LETTERED.match(line.strip())):
                    in_refs = False
                else:
                    continue
            if title:
                flush()
                section = title
                continue
            buffer.append(line)
        flush()
    return blocks


def _looks_broken(texts: list[str]) -> bool:
    words = " ".join(texts).split()
    if len(words) < MIN_WORDS:
        return True
    return sum(map(len, words)) / len(words) > 9  # missing spaces


def extract_pages(pdf_path: Path) -> tuple[list[str], str]:
    """Extract one string per page with pypdf, falling back to PyMuPDF."""
    texts: list[str] = []
    try:
        from pypdf import PdfReader

        texts = [page.extract_text() or "" for page in PdfReader(pdf_path).pages]
    except Exception as err:  # malformed PDFs raise many unrelated types
        log.warning("pypdf failed on %s: %s", pdf_path.name, err)
    if not _looks_broken(texts):
        return texts, "pypdf"
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return [page.get_text() for page in doc], "pymupdf"


def month_windows(end: date, months: int) -> list[tuple[int, int]]:
    out = []
    year, month = end.year, end.month
    for _ in range(months):
        out.append((year, month))
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    return out[::-1]


def search_candidates(category: str, end: date, months: int, seed: int) -> list[list[dict]]:
    """Candidates per month, drawn from seeded random days so the sample spans the window."""
    import arxiv

    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    rng = random.Random(seed)
    per_month = []
    for year, month in month_windows(end, months):
        pool: dict[str, dict] = {}
        for day in rng.sample(range(1, calendar.monthrange(year, month)[1] + 1), 3):
            stamp = f"{year}{month:02d}{day:02d}"
            search = arxiv.Search(
                query=f"cat:{category} AND submittedDate:[{stamp}0000 TO {stamp}2359]",
                max_results=100,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            for r in client.results(search):
                if r.primary_category != category or not r.pdf_url:
                    continue
                doc_id = re.sub(r"v\d+$", "", r.get_short_id())
                pool[doc_id] = {
                    "doc_id": doc_id,
                    "version_id": r.get_short_id(),
                    "title": " ".join(r.title.split()),
                    "published": r.published.date().isoformat(),
                    "pdf_url": r.pdf_url,
                }
        ordered = [pool[k] for k in sorted(pool)]
        rng.shuffle(ordered)
        log.info("%d-%02d: %d candidates", year, month, len(ordered))
        per_month.append(ordered)
    return per_month


def download(url: str, dest: Path, delay: float) -> bool:
    if dest.exists():
        return True
    time.sleep(delay)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=90) as response:
            body = response.read()
    except OSError as err:
        log.warning("download failed %s: %s", url, err)
        return False
    if not body.startswith(b"%PDF"):
        log.warning("not a PDF: %s", url)
        return False
    part = dest.with_suffix(".part")
    part.write_bytes(body)
    part.replace(dest)
    return True


def process(paper: dict, data_dir: Path, delay: float) -> bool:
    """Download, extract and clean one paper. Returns False if it is unusable."""
    name = paper["doc_id"].replace("/", "_")
    doc_path = data_dir / "docs" / f"{name}.json"
    if doc_path.exists():
        return True
    pdf_path = data_dir / "pdf" / f"{name}.pdf"
    if not download(paper["pdf_url"], pdf_path, delay):
        return False
    try:
        texts, engine = extract_pages(pdf_path)
        blocks = to_blocks(texts)
    except Exception as err:
        log.warning("extraction failed %s: %s", name, err)
        return False
    n_words = sum(len(b["text"].split()) for b in blocks)
    if not MIN_WORDS <= n_words <= MAX_WORDS:
        log.warning("skipping %s: %d words", name, n_words)
        return False
    write_json(doc_path, {**paper, "extractor": engine, "n_words": n_words, "blocks": blocks})
    return True


def ingest(args: argparse.Namespace) -> None:
    data_dir: Path = args.data_dir
    (data_dir / "pdf").mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and not args.refresh:
        papers = read_json(manifest_path)
        log.info("reusing manifest with %d papers", len(papers))
        done = sum(process(p, data_dir, args.delay) for p in papers)
        log.info("done: %d/%d papers", done, len(papers))
        return

    per_month = search_candidates(args.category, args.end, args.months, args.seed)
    accepted: list[dict] = []
    for i, candidates in enumerate(per_month):
        # Spread any shortfall from earlier months over the remaining ones.
        quota = -(-(args.n - len(accepted)) // (len(per_month) - i))
        taken = 0
        for paper in candidates:
            if taken >= quota:
                break
            if process(paper, data_dir, args.delay):
                accepted.append(paper)
                taken += 1
        log.info("month %d/%d: %d papers so far", i + 1, len(per_month), len(accepted))
    write_json(manifest_path, accepted)
    log_config(manifest_path, vars(args))
    log.info("done: %d papers", len(accepted))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--category", default="cs.CL")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 30))
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between PDF downloads")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--refresh", action="store_true", help="ignore an existing manifest")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    ingest(ap.parse_args(argv))


if __name__ == "__main__":
    main()
