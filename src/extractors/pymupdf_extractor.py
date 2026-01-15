"""PyMuPDF-based PDF extractor."""

from pathlib import Path

import pymupdf4llm

from src.models import Document
from .base import Extractor


class PyMuPDFExtractor(Extractor):
    """
    Fast PDF extraction using PyMuPDF with markdown output.

    Best for: General purpose, speed-critical applications.
    Outputs clean markdown preserving document structure.
    """

    @property
    def name(self) -> str:
        return "pymupdf"

    def _extract(self, pdf_path: Path) -> Document:
        md_text = pymupdf4llm.to_markdown(str(pdf_path))

        # Extract page-by-page for page-level chunking support
        pages = []
        import pymupdf
        with pymupdf.open(str(pdf_path)) as doc:
            for page in doc:
                page_text = page.get_text("text")
                pages.append(page_text)

        return Document(
            source_path=str(pdf_path),
            content=md_text,
            pages=pages,
            metadata={"format": "markdown"},
        )
