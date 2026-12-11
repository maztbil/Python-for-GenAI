import re

if __package__:
    from .fixed_char_chunking import Chunk
else:
    from fixed_char_chunking import Chunk


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """
    Split on natural boundaries (paragraphs → sentences → words).
    Preserves semantic units better than fixed-size splitting.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    body_size = chunk_size - overlap

    def split_ranges(start: int, end: int, seps: list[str]):
        if end - start <= body_size:
            yield start, end
            return
        if not seps or not seps[0]:
            for position in range(start, end, body_size):
                yield position, min(end, position + body_size)
            return

        separator, *remaining = seps
        boundaries = [
            start + match.end()
            for match in re.finditer(re.escape(separator), text[start:end])
            if start + match.end() < end
        ]
        chunk_start = previous = start
        for boundary in [*boundaries, end]:
            if boundary - chunk_start > body_size:
                if chunk_start < previous:
                    yield chunk_start, previous
                    chunk_start = previous
                if boundary - chunk_start > body_size:
                    yield from split_ranges(chunk_start, boundary, remaining)
                    chunk_start = boundary
            previous = boundary
        if chunk_start < end:
            yield chunk_start, end

    chunks = []
    if text:
        for idx, (start, end) in enumerate(split_ranges(0, len(text), separators)):
            start = max(0, start - overlap)
            chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
    return chunks


if __name__ == "__main__":
    text = """
    RAG stands for Retrieval-Augmented Generation.

    It combines a retriever and a generator. The retriever finds relevant
    documents from a knowledge base. The generator uses those documents
    to produce a grounded answer.

    There are three main variants of RAG: naive RAG, advanced RAG, and
    modular RAG. Each offers different trade-offs in complexity and quality.
    """

    chunks = recursive_split(text.strip(), "rag_doc", chunk_size=150, overlap=20)
    for c in chunks:
        print(f"  Chunk {c.chunk_index} ({len(c.text)} chars): {c.text[:60]}...")
