"""Base class for text chunkers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import List

import structlog
import tiktoken

from src.models import Document, Chunk

logger = structlog.get_logger()


class Chunker(ABC):
    """Abstract base class for text chunking strategies."""

    def __init__(self):
        self._tokenizer = tiktoken.get_encoding("cl100k_base")

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this chunker."""
        pass

    @abstractmethod
    def _chunk(self, document: Document) -> list[Chunk]:
        """Internal chunking implementation."""
        pass

    def chunk(self, document: Document) -> list[Chunk]:
        """
        Split document into chunks.

        Args:
            document: Document to chunk.

        Returns:
            List of Chunk objects with metadata.
        """
        logger.info("chunking_document", chunker=self.name, source=document.source_path)
        start_time = time.perf_counter()

        chunks = self._chunk(document)

        # Add token counts to each chunk
        for chunk in chunks:
            chunk.metadata["token_count"] = len(self._tokenizer.encode(chunk.content))
            chunk.metadata["chunker"] = self.name

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        avg_tokens = sum(c.metadata["token_count"] for c in chunks) / len(chunks) if chunks else 0

        logger.info(
            "chunking_complete",
            chunker=self.name,
            chunk_count=len(chunks),
            avg_tokens=round(avg_tokens, 1),
            time_ms=round(elapsed_ms, 2),
        )

        return chunks

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken."""
        return len(self._tokenizer.encode(text))
