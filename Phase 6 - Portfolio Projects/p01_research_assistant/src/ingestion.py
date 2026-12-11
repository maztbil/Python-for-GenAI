# src/ingestion.py
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Optional

import pdfplumber


@dataclass
class DocumentChunk:
    text: str
    source: str  # filename
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int
    doc_id: str = field(init=False)

    def __post_init__(self):
        identity = f"{self.source}\0{self.page}\0{self.chunk_index}\0{self.text}"
        self.doc_id = sha256(identity.encode()).hexdigest()


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Extract (text, page_number) tuples from a PDF."""
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append((text, i))
    return pages


def load_text(path: str | Path) -> list[tuple[str, int]]:
    """Load a plain-text or markdown file as a single page."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, 1)] if text else []


def chunk_page(
    text: str,
    source: str,
    page: int,
    start_index: int = 0,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a page's text into overlapping chunks."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            separator = text.rfind("\n\n", start + overlap + 1, end)
            if separator != -1:
                end = separator
        region = text[start:end]
        if region.strip():
            chunks.append(
                DocumentChunk(
                    text=region.strip(),
                    source=source,
                    page=page,
                    chunk_index=start_index + len(chunks),
                    char_start=start + len(region) - len(region.lstrip()),
                    char_end=start + len(region.rstrip()),
                )
            )
        if end == len(text):
            break
        start = end - overlap
    return chunks


def ingest_file(
    path: str | Path, chunk_size: int = 800, overlap: int = 100, source_name: str | None = None
) -> list[DocumentChunk]:
    """Load and chunk any supported file type."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = load_pdf(path)
    elif suffix in (".txt", ".md"):
        pages = load_text(path)
    else:
        raise ValueError(f"Unsupported file type:{suffix}. Use .pdf, .txt, or .md")

    all_chunks: list[DocumentChunk] = []
    for text, page_num in pages:
        new_chunks = chunk_page(
            text=text,
            source=source_name or path.name,
            page=page_num,
            start_index=len(all_chunks),
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(new_chunks)

    return all_chunks
