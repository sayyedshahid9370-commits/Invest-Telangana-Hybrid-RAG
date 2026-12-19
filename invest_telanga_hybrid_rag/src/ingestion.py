"""PDF ingestion and fixed-size character chunking."""
from pathlib import Path
from pypdf import PdfReader


def extract_pages(pdf_path: str):
    """Return one dictionary per page, preserving page numbers."""
    reader = PdfReader(pdf_path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if cleaned:
            pages.append({"page": page_number, "text": cleaned})
    return pages


def fixed_chunk_pages(pages, chunk_size: int = 1000, overlap: int = 150):
    """Split page text into fixed-size character chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    chunks = []
    for item in pages:
        text = item["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": item["page"],
                    "chunk_id": len(chunks) + 1,
                })
            if end >= len(text):
                break
            start = end - overlap
    return chunks
