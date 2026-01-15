"""Docling-based PDF extractor."""

from pathlib import Path

from src.models import Document
from .base import Extractor


class DoclingExtractor(Extractor):
    """
    High-accuracy PDF extraction using Docling.

    Best for: Complex tables, structured documents, enterprise use.
    Uses AI models for layout analysis (DocLayNet) and table recognition (TableFormer).
    """

    @property
    def name(self) -> str:
        return "docling"

    def _extract(self, pdf_path: Path) -> Document:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(pdf_path))

        # Get markdown export
        md_content = result.document.export_to_markdown()

        # Extract pages if available
        pages = []
        for page_no in range(1, result.document.num_pages() + 1):
            page_items = [
                item.text
                for item in result.document.iterate_items()
                if hasattr(item, "prov") and any(p.page_no == page_no for p in item.prov)
            ]
            pages.append("\n".join(page_items))

        return Document(
            source_path=str(pdf_path),
            content=md_content,
            pages=pages if pages else [md_content],
            metadata={
                "format": "markdown",
                "tables_detected": len(list(result.document.tables)),
            },
        )
