"""Data models for the RAG chunking benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, List, Dict


class QuestionCategory(Enum):
    FACTUAL_LOOKUP = "factual_lookup"
    MULTI_HOP = "multi_hop"
    TABLE_QUERY = "table_query"
    SUMMARIZATION = "summarization"
    NEEDLE_IN_HAYSTACK = "needle_in_haystack"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class Document:
    """Represents extracted content from a PDF."""

    source_path: str
    content: str
    pages: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages) if self.pages else 1


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    content: str
    index: int
    source_document: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        return self.metadata.get("token_count", len(self.content.split()))


@dataclass
class Question:
    """Test question with ground truth for evaluation."""

    id: str
    question: str
    ground_truth: str
    category: QuestionCategory = QuestionCategory.FACTUAL_LOOKUP
    source_page: int | None = None
    difficulty: Difficulty = Difficulty.MEDIUM
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""

    question: Question
    retrieved_chunks: list[Chunk]
    generated_answer: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationMetrics:
    """RAGAS evaluation metrics for a single query."""

    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float

    @property
    def composite_score(self) -> float:
        """Weighted composite score as defined in the benchmark plan."""
        return (
            0.3 * self.faithfulness
            + 0.3 * self.answer_relevancy
            + 0.2 * self.context_precision
            + 0.2 * self.context_recall
        )


@dataclass
class ConfigurationResult:
    """Results for a single extractor+chunker configuration."""

    extractor_name: str
    chunker_name: str
    chunk_count: int
    avg_chunk_tokens: float
    metrics: list[EvaluationMetrics]
    total_latency_ms: float
    embedding_cost_usd: float
    llm_cost_usd: float

    @property
    def avg_faithfulness(self) -> float:
        return sum(m.faithfulness for m in self.metrics) / len(self.metrics) if self.metrics else 0

    @property
    def avg_answer_relevancy(self) -> float:
        return sum(m.answer_relevancy for m in self.metrics) / len(self.metrics) if self.metrics else 0

    @property
    def avg_context_precision(self) -> float:
        return sum(m.context_precision for m in self.metrics) / len(self.metrics) if self.metrics else 0

    @property
    def avg_context_recall(self) -> float:
        return sum(m.context_recall for m in self.metrics) / len(self.metrics) if self.metrics else 0

    @property
    def avg_composite_score(self) -> float:
        return sum(m.composite_score for m in self.metrics) / len(self.metrics) if self.metrics else 0

    @property
    def total_cost_usd(self) -> float:
        return self.embedding_cost_usd + self.llm_cost_usd


@dataclass
class BenchmarkResult:
    """Complete benchmark results across all configurations."""

    pdf_files: list[str]
    question_count: int
    configurations: list[ConfigurationResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_best_configuration(self) -> ConfigurationResult | None:
        """Return configuration with highest composite score."""
        if not self.configurations:
            return None
        return max(self.configurations, key=lambda c: c.avg_composite_score)

    def get_configurations_ranked(self) -> list[ConfigurationResult]:
        """Return configurations sorted by composite score descending."""
        return sorted(self.configurations, key=lambda c: c.avg_composite_score, reverse=True)
