"""Recursive character text chunker."""

from __future__ import annotations

from typing import Optional, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.models import Document, Chunk
from .base import Chunker


class RecursiveChunker(Chunker):
    """
    Recursive chunking that respects document structure.

    Splits on natural boundaries (paragraphs, sentences) while maintaining
    target chunk size. The recommended default for most RAG applications.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 77,
        separators: list[str] | None = None,
    ):
        """
        Args:
            chunk_size: Target tokens per chunk (converted to chars internally).
            chunk_overlap: Token overlap between chunks.
            separators: Hierarchy of separators to split on.
        """
        super().__init__()
        # Approximate chars from tokens (avg 4 chars per token)
        self.chunk_size_chars = chunk_size * 4
        self.chunk_overlap_chars = chunk_overlap * 4
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    @property
    def name(self) -> str:
        return "recursive"

    def _chunk(self, document: Document) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size_chars,
            chunk_overlap=self.chunk_overlap_chars,
            separators=self.separators,
            length_function=len,
        )

        texts = splitter.split_text(document.content)

        return [
            Chunk(
                content=text,
                index=i,
                source_document=document.source_path,
                metadata={"separator_used": self._find_separator(text)},
            )
            for i, text in enumerate(texts)
        ]

    def _find_separator(self, text: str) -> str:
        """Identify which separator was likely used."""
        for sep in self.separators:
            if sep in text:
                return repr(sep)
        return "none"
