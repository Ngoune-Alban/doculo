"""Turn a folder of PDFs into page-attributed text chunks.

Chunks carry the source filename and page number all the way through
retrieval, because that is what the citation is built from — Doculo never asks
the model to name its source.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from pypdf import PdfReader

from . import config

# Real SME paperwork is scanned, exported from phone apps, and full of layout
# artefacts. Collapse runs of whitespace but keep paragraph breaks, which carry
# real structure in contracts.
_SPACES = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n\s*\n\s*")


@dataclass
class Chunk:
    doc: str        # filename as shown to the user, e.g. "supplier_agreement.pdf"
    page: int       # 1-based, matching what a person sees in a PDF viewer
    ordinal: int    # position within the page, for stable ids
    text: str
    source: str = ""  # absolute path — the identity key; `doc` is only for display

    @property
    def citation(self) -> str:
        return f"{self.doc}, page {self.page}"


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = _BLANKS.sub("\n\n", text)
    return text.strip()


def split(text: str, *, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split on paragraph boundaries where possible, hard-cut only when forced.

    A payment clause split mid-sentence retrieves badly, so paragraphs are kept
    whole until one alone exceeds the window.
    """
    if len(text) <= size:
        return [text] if text.strip() else []

    out: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            # Pack consecutive short paragraphs together rather than emitting a
            # chunk per line — invoices are mostly short lines, and one line is
            # too little context to answer from.
            if out and len(out[-1]) + len(para) + 2 <= size:
                out[-1] = f"{out[-1]}\n\n{para}"
            else:
                out.append(para)
            continue
        start = 0
        while start < len(para):
            end = min(start + size, len(para))
            if end < len(para):
                # Prefer to break at sentence end, then at a space.
                window = para[start:end]
                for sep in (". ", "; ", " "):
                    cut = window.rfind(sep)
                    if cut > size // 2:
                        end = start + cut + len(sep)
                        break
            out.append(para[start:end].strip())
            if end >= len(para):
                break
            start = max(end - overlap, start + 1)
    return [c for c in out if c.strip()]


@dataclass
class ParsedDoc:
    chunks: list[Chunk]
    pages_without_text: int
    text_fingerprint: str


def read_pdf(path: Path) -> tuple[list[tuple[int, str]], int]:
    """Extract (page_number, text) per page with a text layer, plus total pages.

    Pages with no text layer (pure scans) are skipped rather than failing the
    whole document — a 12-page contract with one scanned annex should still be
    searchable. The caller reports how many pages were skipped.
    """
    reader = PdfReader(str(path))
    total = len(reader.pages)
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        text = clean(raw)
        if text:
            pages.append((i, text))
    return pages, total


def chunk_document(path: Path) -> ParsedDoc:
    """Chunk one PDF and fingerprint its extracted text."""
    pages, total_pages = read_pdf(path)
    source = str(path.resolve())
    chunks: list[Chunk] = []
    for page_no, text in pages:
        for ordinal, piece in enumerate(split(text)):
            chunks.append(
                Chunk(doc=path.name, page=page_no, ordinal=ordinal, text=piece, source=source)
            )
    return ParsedDoc(
        chunks=chunks,
        pages_without_text=total_pages - len(pages),
        text_fingerprint=text_fingerprint(pages),
    )


def stat_key(path: Path) -> str:
    """Cheap change hint: size and whole-second mtime.

    A match means "almost certainly untouched", which lets sync skip parsing
    entirely. A mismatch proves nothing on its own, so it only triggers a parse.
    """
    st = path.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def text_fingerprint(pages: list[tuple[int, str]]) -> str:
    """Hash of the extracted text, which is what retrieval actually indexes.

    Not a hash of the file bytes. Exporting a PDF again — from Word, a phone
    scanner app, or this repo's own generator — rewrites the embedded creation
    timestamp and changes every byte while the text is identical. Fingerprinting
    bytes made a re-export look like an edit and re-embedded the whole corpus.
    """
    h = hashlib.sha256()
    for page_no, text in pages:
        h.update(f"{page_no}\x00{text}\x00".encode("utf-8"))
    return h.hexdigest()


def discover(folder: Path) -> list[Path]:
    """Every PDF under `folder`, recursively, in stable order."""
    return sorted(p for p in folder.rglob("*.pdf") if p.is_file())


def chunk_to_dict(c: Chunk) -> dict:
    return asdict(c)


def chunk_from_dict(d: dict) -> Chunk:
    return Chunk(
        doc=d["doc"],
        page=d["page"],
        ordinal=d["ordinal"],
        text=d["text"],
        source=d.get("source", ""),
    )
