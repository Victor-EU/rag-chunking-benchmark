"""Page-level text chunker."""

from __future__ import annotations

from typing import List

from src.models import Document, Chunk
from .base import Chunker


class PageChunker(Chunker):
    """
    Simple page-level chunking.

    Creates one chunk per document page. Achieved highest accuracy (0.648) in
    NVIDIA benchmarks with lowest variance. Best for structured documents
    where page boundaries are meaningful.
    """

    @property
    def name(self) -> str:
        return "page"

    def _chunk(self, document: Document) -> list[Chunk]:
        if not document.pages:
            # Fallback: treat entire document as single chunk
            return [
                Chunk(
                    content=document.content,
                    index=0,
                    source_document=document.source_path,
                    metadata={"page_number": 1},
                )
            ]

        chunks = []
        for i, page_text in enumerate(document.pages):
            if page_text.strip():
                chunks.append(
                    Chunk(
                        content=page_text.strip(),
                        index=i,
                        source_document=document.source_path,
                        metadata={"page_number": i + 1},
                    )
                )

        return chunks
