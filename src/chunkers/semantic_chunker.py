"""Semantic text chunker using embedding similarity."""

from __future__ import annotations

from typing import List

import numpy as np
from openai import OpenAI

from src.models import Document, Chunk
from .base import Chunker


class SemanticChunker(Chunker):
    """
    Semantic chunking based on embedding similarity breakpoints.

    Groups sentences by meaning, creating chunks at semantic boundaries.
    Higher accuracy but more expensive due to per-sentence embeddings.
    Best for knowledge bases and technical documentation.
    """

    def __init__(
        self,
        breakpoint_threshold: float = 0.5,
        embedding_model: str = "text-embedding-3-small",
        min_chunk_size: int = 100,
        max_chunk_size: int = 1500,
    ):
        """
        Args:
            breakpoint_threshold: Cosine distance threshold for chunk breaks (0-1).
            embedding_model: OpenAI embedding model to use.
            min_chunk_size: Minimum characters per chunk.
            max_chunk_size: Maximum characters per chunk.
        """
        super().__init__()
        self.breakpoint_threshold = breakpoint_threshold
        self.embedding_model = embedding_model
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.client = OpenAI()

    @property
    def name(self) -> str:
        return "semantic"

    def _chunk(self, document: Document) -> list[Chunk]:
        sentences = self._split_sentences(document.content)
        if len(sentences) <= 1:
            return [
                Chunk(content=document.content, index=0, source_document=document.source_path)
            ]

        embeddings = self._get_embeddings(sentences)
        breakpoints = self._find_breakpoints(embeddings)

        # Create chunks from breakpoints
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0

        for i, sentence in enumerate(sentences):
            current_chunk.append(sentence)
            current_length += len(sentence)

            should_break = (
                i in breakpoints
                or current_length >= self.max_chunk_size
                or i == len(sentences) - 1
            )

            if should_break and current_length >= self.min_chunk_size:
                chunk_text = " ".join(current_chunk)
                chunks.append(
                    Chunk(
                        content=chunk_text,
                        index=chunk_index,
                        source_document=document.source_path,
                        metadata={"sentence_count": len(current_chunk)},
                    )
                )
                current_chunk = []
                current_length = 0
                chunk_index += 1

        # Handle remaining sentences
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            if chunks and len(chunk_text) < self.min_chunk_size:
                # Merge with previous chunk
                chunks[-1].content += " " + chunk_text
            else:
                chunks.append(
                    Chunk(
                        content=chunk_text,
                        index=chunk_index,
                        source_document=document.source_path,
                        metadata={"sentence_count": len(current_chunk)},
                    )
                )

        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        import re

        # Simple sentence splitting on common terminators
        sentences = re.split(r"(?<=[.!?])\s+", text)
        # Filter empty sentences and limit max sentence length
        cleaned = []
        for s in sentences:
            s = s.strip()
            if s and len(s) > 1:  # Skip empty or single-char "sentences"
                # Truncate very long sentences to avoid API issues
                if len(s) > 8000:
                    s = s[:8000]
                cleaned.append(s)
        return cleaned

    def _get_embeddings(self, sentences: list[str]) -> np.ndarray:
        """Get embeddings for all sentences with batching."""
        # Batch to respect OpenAI limits: 250k tokens per request, 2048 inputs
        max_tokens_per_batch = 250_000
        max_inputs_per_batch = 2048

        all_embeddings = []
        batches = []
        current_batch = []
        current_tokens = 0

        for sentence in sentences:
            # Estimate tokens (rough: 4 chars per token)
            est_tokens = len(sentence) // 4 + 1

            if (current_tokens + est_tokens > max_tokens_per_batch or
                len(current_batch) >= max_inputs_per_batch):
                if current_batch:
                    batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.append(sentence)
            current_tokens += est_tokens

        if current_batch:
            batches.append(current_batch)

        # Process batches
        for batch in batches:
            response = self.client.embeddings.create(model=self.embedding_model, input=batch)
            all_embeddings.extend([e.embedding for e in response.data])

        return np.array(all_embeddings)

    def _find_breakpoints(self, embeddings: np.ndarray) -> set[int]:
        """Find indices where semantic breaks should occur."""
        breakpoints = set()

        for i in range(len(embeddings) - 1):
            # Cosine distance between consecutive sentences
            cos_sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            cos_dist = 1 - cos_sim

            if cos_dist > self.breakpoint_threshold:
                breakpoints.add(i)

        return breakpoints
