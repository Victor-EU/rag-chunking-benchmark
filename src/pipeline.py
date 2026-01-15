"""Main benchmark pipeline orchestration."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Dict

import structlog
from tqdm import tqdm

from src.config import BenchmarkConfig, ChunkerConfig
from src.models import (
    Document,
    Question,
    QuestionCategory,
    Difficulty,
    ConfigurationResult,
    BenchmarkResult,
    EvaluationMetrics,
)
from src.extractors import (
    Extractor,
    PyMuPDFExtractor,
    DoclingExtractor,
    VisionExtractor,
)
from src.chunkers import (
    Chunker,
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
    PageChunker,
    HybridChunker,
)
from src.vector_store import VectorStore
from src.evaluator import Evaluator

logger = structlog.get_logger()


class BenchmarkPipeline:
    """
    Main orchestrator for the RAG chunking benchmark.

    Coordinates extraction, chunking, embedding, retrieval, and evaluation
    across all configured combinations.
    """

    def __init__(self, config: BenchmarkConfig):
        """
        Args:
            config: Benchmark configuration.
        """
        self.config = config
        self.vector_store = VectorStore(
            persist_dir=config.results_dir / "chroma_db",
            embedding_model=config.openai.embedding_model,
        )
        self.evaluator = Evaluator(
            llm_model=config.openai.llm_model,
            embedding_model=config.openai.embedding_model,
        )
        # Cache for extracted documents: {extractor_name: {pdf_path: Document}}
        self._extraction_cache: Dict[str, Dict[str, Document]] = {}

    def _create_extractor(self, name: str) -> Extractor:
        """Factory method for extractors."""
        extractors = {
            "pymupdf": PyMuPDFExtractor,
            "docling": DoclingExtractor,
            "vision": lambda: VisionExtractor(model="gpt-4o"),
        }
        if name not in extractors:
            raise ValueError(f"Unknown extractor: {name}")
        return extractors[name]()

    def _create_chunker(self, config: ChunkerConfig) -> Chunker:
        """Factory method for chunkers."""
        if config.type == "fixed":
            return FixedSizeChunker(chunk_size=config.chunk_size, overlap=config.overlap)
        elif config.type == "recursive":
            return RecursiveChunker(
                chunk_size=config.chunk_size,
                chunk_overlap=config.overlap,
                separators=config.separators,
            )
        elif config.type == "semantic":
            return SemanticChunker(breakpoint_threshold=config.breakpoint_threshold)
        elif config.type == "page":
            return PageChunker()
        elif config.type == "hybrid":
            return HybridChunker(
                chunk_size=config.chunk_size,
                semantic_threshold=config.breakpoint_threshold,
            )
        else:
            raise ValueError(f"Unknown chunker type: {config.type}")

    def load_questions(self) -> list[Question]:
        """Load test questions from the questions directory."""
        questions_dir = self.config.data_dir / "questions"
        questions = []

        if not questions_dir.exists():
            logger.warning("no_questions_dir", path=str(questions_dir))
            return questions

        for json_file in questions_dir.glob("*.json"):
            with open(json_file) as f:
                data = json.load(f)

            for q in data.get("questions", []):
                questions.append(
                    Question(
                        id=q["id"],
                        question=q["question"],
                        ground_truth=q["ground_truth"],
                        category=QuestionCategory(q.get("category", "factual_lookup")),
                        source_page=q.get("source_page"),
                        difficulty=Difficulty(q.get("difficulty", "medium")),
                    )
                )

        logger.info("loaded_questions", count=len(questions))
        return questions

    def extract_documents(
        self, extractor: Extractor, pdf_files: list[Path]
    ) -> list[Document]:
        """
        Extract documents from PDFs, using cache if available.

        Args:
            extractor: PDF extractor to use.
            pdf_files: List of PDF files to process.

        Returns:
            List of extracted Documents.
        """
        extractor_name = extractor.name

        if extractor_name not in self._extraction_cache:
            self._extraction_cache[extractor_name] = {}

        documents = []
        for pdf_path in pdf_files:
            path_str = str(pdf_path)

            # Check cache first
            if path_str in self._extraction_cache[extractor_name]:
                logger.info("using_cached_extraction", extractor=extractor_name, pdf=pdf_path.name)
                documents.append(self._extraction_cache[extractor_name][path_str])
            else:
                # Extract and cache
                try:
                    document = extractor.extract(pdf_path)
                    self._extraction_cache[extractor_name][path_str] = document
                    documents.append(document)
                except Exception as e:
                    logger.error("extraction_failed", pdf=str(pdf_path), error=str(e))

        return documents

    def run_configuration(
        self,
        extractor: Extractor,
        chunker: Chunker,
        documents: list[Document],
        questions: list[Question],
    ) -> ConfigurationResult:
        """
        Run benchmark for a single extractor+chunker configuration.

        Args:
            extractor: PDF extractor (for naming).
            chunker: Chunking strategy to use.
            documents: Pre-extracted documents.
            questions: Test questions for evaluation.

        Returns:
            ConfigurationResult with all metrics.
        """
        config_name = f"{extractor.name}_{chunker.name}"
        logger.info("running_configuration", config=config_name)

        # Reset cost counters
        self.vector_store.reset_token_counter()
        self.evaluator.reset_token_counter()

        # Chunk all documents
        all_chunks = []
        for document in documents:
            try:
                chunks = chunker.chunk(document)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error("chunking_failed", source=document.source_path, error=str(e))
                continue

        if not all_chunks:
            logger.error("no_chunks_generated", config=config_name)
            return ConfigurationResult(
                extractor_name=extractor.name,
                chunker_name=chunker.name,
                chunk_count=0,
                avg_chunk_tokens=0,
                metrics=[],
                total_latency_ms=0,
                embedding_cost_usd=0,
                llm_cost_usd=0,
            )

        # Embed chunks
        collection = self.vector_store.embed_chunks(all_chunks, config_name)

        # Evaluate on questions
        metrics_list = []
        total_latency = 0

        for question in tqdm(questions, desc=f"Evaluating {config_name}"):
            # Retrieve context
            contexts, distances, latency_ms = self.vector_store.query(
                collection, question.question, top_k=self.config.retrieval.top_k
            )
            total_latency += latency_ms

            # Generate answer
            answer, _, _ = self.evaluator.generate_answer(question.question, contexts)

            # Evaluate
            metrics = self.evaluator.evaluate_single(question, contexts, answer)
            metrics_list.append(metrics)

        # Calculate costs
        embedding_cost = self.vector_store.get_embedding_cost()
        llm_cost = self.evaluator.get_llm_cost()

        avg_tokens = sum(c.metadata.get("token_count", 0) for c in all_chunks) / len(all_chunks)

        # Cleanup
        self.vector_store.delete_collection(config_name)

        return ConfigurationResult(
            extractor_name=extractor.name,
            chunker_name=chunker.name,
            chunk_count=len(all_chunks),
            avg_chunk_tokens=avg_tokens,
            metrics=metrics_list,
            total_latency_ms=total_latency,
            embedding_cost_usd=embedding_cost,
            llm_cost_usd=llm_cost,
        )

    def run(self) -> BenchmarkResult:
        """
        Run the complete benchmark across all configurations.

        Returns:
            BenchmarkResult with all configuration results.
        """
        logger.info("starting_benchmark")
        start_time = time.perf_counter()

        # Load PDFs and questions
        pdf_dir = self.config.data_dir / "pdfs"
        pdf_files = list(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []

        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

        questions = self.load_questions()
        if not questions:
            raise ValueError("No test questions found")

        logger.info("benchmark_inputs", pdfs=len(pdf_files), questions=len(questions))

        # Get enabled extractors and chunkers
        enabled_extractors = [e for e in self.config.extractors if e.enabled]
        enabled_chunkers = [c for c in self.config.chunkers if c.enabled]

        total_configs = len(enabled_extractors) * len(enabled_chunkers)
        logger.info("configurations_to_test", count=total_configs)

        # Run all configurations
        results = []
        for ext_config in enabled_extractors:
            extractor = self._create_extractor(ext_config.name)

            # Extract all documents once per extractor (cached)
            logger.info("extracting_documents", extractor=ext_config.name, count=len(pdf_files))
            documents = self.extract_documents(extractor, pdf_files)

            if not documents:
                logger.error("no_documents_extracted", extractor=ext_config.name)
                continue

            # Run each chunker on the cached documents
            for chunk_config in enabled_chunkers:
                chunker = self._create_chunker(chunk_config)

                try:
                    result = self.run_configuration(extractor, chunker, documents, questions)
                    results.append(result)
                except Exception as e:
                    logger.error(
                        "configuration_failed",
                        extractor=ext_config.name,
                        chunker=chunk_config.name,
                        error=str(e),
                    )

        elapsed_s = time.perf_counter() - start_time
        logger.info("benchmark_complete", elapsed_s=round(elapsed_s, 2), configs_run=len(results))

        return BenchmarkResult(
            pdf_files=[str(p) for p in pdf_files],
            question_count=len(questions),
            configurations=results,
            metadata={
                "total_runtime_s": elapsed_s,
                "config_count": len(results),
            },
        )
