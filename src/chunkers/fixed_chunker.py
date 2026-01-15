"""Fixed-size text chunker."""

from __future__ import annotations

from typing import List

from src.models import Document, Chunk
from .base import Chunker


class FixedSizeChunker(Chunker):
    """
    Simple fixed-size chunking by token count.

    Splits text into chunks of approximately equal token size with overlap.
    Fast and predictable but may break mid-sentence.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 77):
        """
        Args:
            chunk_size: Target tokens per chunk.
            overlap: Token overlap between consecutive chunks.
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.overlap = overlap

    @property
    def name(self) -> str:
        return f"fixed_{self.chunk_size}"

    def _chunk(self, document: Document) -> list[Chunk]:
        tokens = self._tokenizer.encode(document.content)
        chunks = []
        start = 0
        index = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self._tokenizer.decode(chunk_tokens)

            chunks.append(
                Chunk(
                    content=chunk_text,
                    index=index,
                    source_document=document.source_path,
                    metadata={"start_token": start, "end_token": end},
                )
            )

            start = end - self.overlap if end < len(tokens) else end
            index += 1

        return chunks
