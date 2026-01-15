"""ChromaDB vector store wrapper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import chromadb
from openai import OpenAI
import structlog
import tiktoken

from src.models import Chunk

logger = structlog.get_logger()

# Token counter for accurate batching
_tokenizer = tiktoken.get_encoding("cl100k_base")

# OpenAI embedding pricing (per 1M tokens)
EMBEDDING_COSTS = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


class VectorStore:
    """
    ChromaDB-based vector store with OpenAI embeddings.

    Provides embedding, storage, and retrieval operations for the benchmark.
    Tracks token usage and costs for reporting.
    """

    def __init__(
        self,
        persist_dir: str | Path = "./chroma_db",
        embedding_model: str = "text-embedding-3-small",
    ):
        """
        Args:
            persist_dir: Directory to persist ChromaDB data (unused, kept for API compatibility).
            embedding_model: OpenAI embedding model to use.
        """
        self.embedding_model = embedding_model
        self.openai = OpenAI()
        self.total_tokens_used = 0

        # Use ephemeral client (in-memory) for benchmark
        self.client = chromadb.Client()

    def create_collection(self, name: str) -> chromadb.Collection:
        """Create or get a collection by name."""
        # Delete if exists for clean benchmark runs
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        return self.client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def embed_chunks(self, chunks: list[Chunk], collection_name: str) -> chromadb.Collection:
        """
        Embed and store chunks in a collection.

        Args:
            chunks: List of chunks to embed.
            collection_name: Name for the ChromaDB collection.

        Returns:
            The ChromaDB collection with embedded chunks.
        """
        if not chunks:
            raise ValueError("No chunks to embed")

        collection = self.create_collection(collection_name)
        logger.info("embedding_chunks", collection=collection_name, count=len(chunks))
        start_time = time.perf_counter()

        # Batch embeddings respecting OpenAI limits:
        # - Max 2048 inputs per call
        # - Max 300,000 tokens per call (use 150k as safe limit for margin)
        max_tokens_per_batch = 150_000
        max_inputs_per_batch = 2048
        all_embeddings = []
        texts = [c.content for c in chunks]

        # Count tokens accurately using tiktoken
        token_counts = [len(_tokenizer.encode(t)) for t in texts]
        total_tokens = sum(token_counts)
        logger.info("token_count_summary", total=total_tokens, avg=round(total_tokens / len(texts), 1))

        # Create batches respecting both limits
        batches = []
        current_batch_indices = []
        current_batch_tokens = 0

        for i, tokens in enumerate(token_counts):
            # Check if adding this chunk would exceed limits
            if (current_batch_tokens + tokens > max_tokens_per_batch or
                len(current_batch_indices) >= max_inputs_per_batch):
                if current_batch_indices:
                    batches.append((current_batch_indices, current_batch_tokens))
                current_batch_indices = []
                current_batch_tokens = 0

            current_batch_indices.append(i)
            current_batch_tokens += tokens

        if current_batch_indices:
            batches.append((current_batch_indices, current_batch_tokens))

        logger.info("embedding_batches", count=len(batches), total_chunks=len(chunks))

        for batch_idx, (batch_indices, batch_tokens) in enumerate(batches):
            batch_texts = [texts[i] for i in batch_indices]
            logger.info("embedding_batch", batch=batch_idx + 1, chunks=len(batch_indices), tokens=batch_tokens)
            response = self.openai.embeddings.create(model=self.embedding_model, input=batch_texts)

            # Map embeddings back to original order
            for i, idx in enumerate(batch_indices):
                # Extend all_embeddings to accommodate
                while len(all_embeddings) <= idx:
                    all_embeddings.append(None)
                all_embeddings[idx] = response.data[i].embedding

            self.total_tokens_used += response.usage.total_tokens

        # Add to collection
        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=all_embeddings,
            documents=texts,
            metadatas=[
                {
                    "index": c.index,
                    "source": c.source_document,
                    "token_count": c.metadata.get("token_count", 0),
                }
                for c in chunks
            ],
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            "embedding_complete",
            collection=collection_name,
            time_ms=round(elapsed_ms, 2),
            tokens=self.total_tokens_used,
        )

        return collection

    def query(
        self, collection: chromadb.Collection, query_text: str, top_k: int = 5
    ) -> tuple[list[str], list[float], float]:
        """
        Query the collection for similar chunks.

        Args:
            collection: ChromaDB collection to query.
            query_text: Query string.
            top_k: Number of results to return.

        Returns:
            Tuple of (documents, distances, latency_ms).
        """
        start_time = time.perf_counter()

        # Embed query
        response = self.openai.embeddings.create(model=self.embedding_model, input=[query_text])
        query_embedding = response.data[0].embedding
        self.total_tokens_used += response.usage.total_tokens

        # Query collection
        results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

        latency_ms = (time.perf_counter() - start_time) * 1000

        documents = results["documents"][0] if results["documents"] else []
        distances = results["distances"][0] if results["distances"] else []

        return documents, distances, latency_ms

    def get_embedding_cost(self) -> float:
        """Calculate total embedding cost in USD."""
        cost_per_token = EMBEDDING_COSTS.get(self.embedding_model, 0.02) / 1_000_000
        return self.total_tokens_used * cost_per_token

    def reset_token_counter(self) -> None:
        """Reset token usage counter."""
        self.total_tokens_used = 0

    def delete_collection(self, name: str) -> None:
        """Delete a collection by name."""
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
