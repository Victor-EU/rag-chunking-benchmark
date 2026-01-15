#!/usr/bin/env python3
"""
RAG Chunking Benchmark - Main Entry Point

Usage:
    python run_benchmark.py [--config CONFIG_PATH]

Environment:
    OPENAI_API_KEY: Required for embeddings and LLM evaluation
"""

import argparse
import os
import sys
from pathlib import Path

import structlog

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer(colors=True),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()


def main():
    parser = argparse.ArgumentParser(
        description="RAG Chunking Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without running benchmark",
    )
    args = parser.parse_args()

    # Validate environment
    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable not set")
        sys.exit(1)

    # Add project root to path
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))

    from src.config import BenchmarkConfig
    from src.pipeline import BenchmarkPipeline
    from src.reporter import ResultsReporter

    # Load configuration
    if args.config.exists():
        logger.info("loading_config", path=str(args.config))
        config = BenchmarkConfig.from_yaml(args.config)
    else:
        logger.info("using_default_config")
        config = BenchmarkConfig.default()

    # Validate data directory
    pdf_dir = config.data_dir / "pdfs"
    questions_dir = config.data_dir / "questions"

    if not pdf_dir.exists():
        logger.error("pdf_directory_not_found", path=str(pdf_dir))
        print(f"\nCreate {pdf_dir} and add your PDF files.")
        sys.exit(1)

    pdf_count = len(list(pdf_dir.glob("*.pdf")))
    if pdf_count == 0:
        logger.error("no_pdf_files", path=str(pdf_dir))
        print(f"\nNo PDF files found in {pdf_dir}")
        sys.exit(1)

    if not questions_dir.exists():
        logger.error("questions_directory_not_found", path=str(questions_dir))
        print(f"\nCreate {questions_dir} and add question JSON files.")
        print("See rag_chunking_benchmark_plan.md for question format.")
        sys.exit(1)

    question_files = list(questions_dir.glob("*.json"))
    if not question_files:
        logger.error("no_question_files", path=str(questions_dir))
        print(f"\nNo question JSON files found in {questions_dir}")
        sys.exit(1)

    # Count configurations
    enabled_extractors = sum(1 for e in config.extractors if e.enabled)
    enabled_chunkers = sum(1 for c in config.chunkers if c.enabled)
    total_configs = enabled_extractors * enabled_chunkers

    logger.info(
        "benchmark_configuration",
        pdfs=pdf_count,
        question_files=len(question_files),
        extractors=enabled_extractors,
        chunkers=enabled_chunkers,
        total_configurations=total_configs,
    )

    if args.dry_run:
        print("\nDry run complete. Configuration is valid.")
        print(f"  - {pdf_count} PDF files")
        print(f"  - {len(question_files)} question files")
        print(f"  - {total_configs} configurations to test")
        return

    # Run benchmark
    pipeline = BenchmarkPipeline(config)
    results = pipeline.run()

    # Generate reports
    reporter = ResultsReporter(config.results_dir)
    report_paths = reporter.generate_all(results)

    print("\nReports saved to:")
    for name, path in report_paths.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
