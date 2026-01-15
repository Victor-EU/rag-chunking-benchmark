"""Results reporting and export."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict

import pandas as pd
import structlog

from src.models import BenchmarkResult, ConfigurationResult

logger = structlog.get_logger()


class ResultsReporter:
    """
    Generates benchmark reports in various formats.

    Outputs JSON, CSV, and summary reports.
    """

    def __init__(self, results_dir: Path):
        """
        Args:
            results_dir: Directory to write reports.
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def save_json(self, result: BenchmarkResult, filename: str = "benchmark_results.json") -> Path:
        """Save complete results as JSON."""
        output_path = self.results_dir / filename

        # Convert to serializable dict
        data = {
            "timestamp": datetime.now().isoformat(),
            "pdf_files": result.pdf_files,
            "question_count": result.question_count,
            "metadata": result.metadata,
            "configurations": [self._config_to_dict(c) for c in result.configurations],
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("saved_json_results", path=str(output_path))
        return output_path

    def _config_to_dict(self, config: ConfigurationResult) -> dict:
        """Convert ConfigurationResult to serializable dict."""
        return {
            "extractor": config.extractor_name,
            "chunker": config.chunker_name,
            "chunk_count": config.chunk_count,
            "avg_chunk_tokens": round(config.avg_chunk_tokens, 2),
            "metrics": {
                "avg_faithfulness": round(config.avg_faithfulness, 4),
                "avg_answer_relevancy": round(config.avg_answer_relevancy, 4),
                "avg_context_precision": round(config.avg_context_precision, 4),
                "avg_context_recall": round(config.avg_context_recall, 4),
                "avg_composite_score": round(config.avg_composite_score, 4),
            },
            "total_latency_ms": round(config.total_latency_ms, 2),
            "embedding_cost_usd": round(config.embedding_cost_usd, 6),
            "llm_cost_usd": round(config.llm_cost_usd, 6),
            "total_cost_usd": round(config.total_cost_usd, 6),
        }

    def save_csv(self, result: BenchmarkResult, filename: str = "benchmark_summary.csv") -> Path:
        """Save summary results as CSV."""
        output_path = self.results_dir / filename

        rows = []
        for config in result.configurations:
            rows.append(
                {
                    "extractor": config.extractor_name,
                    "chunker": config.chunker_name,
                    "chunk_count": config.chunk_count,
                    "avg_chunk_tokens": round(config.avg_chunk_tokens, 2),
                    "faithfulness": round(config.avg_faithfulness, 4),
                    "answer_relevancy": round(config.avg_answer_relevancy, 4),
                    "context_precision": round(config.avg_context_precision, 4),
                    "context_recall": round(config.avg_context_recall, 4),
                    "composite_score": round(config.avg_composite_score, 4),
                    "latency_ms": round(config.total_latency_ms, 2),
                    "cost_usd": round(config.total_cost_usd, 6),
                }
            )

        df = pd.DataFrame(rows)
        df = df.sort_values("composite_score", ascending=False)
        df.to_csv(output_path, index=False)

        logger.info("saved_csv_results", path=str(output_path))
        return output_path

    def save_best_config(
        self, result: BenchmarkResult, filename: str = "best_config.json"
    ) -> Path | None:
        """Save the best performing configuration."""
        best = result.get_best_configuration()
        if not best:
            return None

        output_path = self.results_dir / filename
        with open(output_path, "w") as f:
            json.dump(self._config_to_dict(best), f, indent=2)

        logger.info("saved_best_config", path=str(output_path))
        return output_path

    def print_summary(self, result: BenchmarkResult) -> None:
        """Print a summary to console."""
        print("\n" + "=" * 70)
        print("RAG CHUNKING BENCHMARK RESULTS")
        print("=" * 70)
        print(f"\nPDFs tested: {len(result.pdf_files)}")
        print(f"Questions: {result.question_count}")
        print(f"Configurations tested: {len(result.configurations)}")
        print(f"Total runtime: {result.metadata.get('total_runtime_s', 0):.1f}s")

        print("\n" + "-" * 70)
        print("TOP 5 CONFIGURATIONS (by composite score)")
        print("-" * 70)
        print(
            f"{'Rank':<5} {'Extractor':<12} {'Chunker':<12} "
            f"{'Score':<8} {'Faith.':<8} {'Rel.':<8} {'Cost':<10}"
        )
        print("-" * 70)

        for i, config in enumerate(result.get_configurations_ranked()[:5], 1):
            print(
                f"{i:<5} {config.extractor_name:<12} {config.chunker_name:<12} "
                f"{config.avg_composite_score:.4f}  {config.avg_faithfulness:.4f}  "
                f"{config.avg_answer_relevancy:.4f}  ${config.total_cost_usd:.4f}"
            )

        print("\n" + "-" * 70)
        print("BEST CONFIGURATION")
        print("-" * 70)

        best = result.get_best_configuration()
        if best:
            print(f"Extractor: {best.extractor_name}")
            print(f"Chunker: {best.chunker_name}")
            print(f"Composite Score: {best.avg_composite_score:.4f}")
            print(f"  - Faithfulness: {best.avg_faithfulness:.4f}")
            print(f"  - Answer Relevancy: {best.avg_answer_relevancy:.4f}")
            print(f"  - Context Precision: {best.avg_context_precision:.4f}")
            print(f"  - Context Recall: {best.avg_context_recall:.4f}")
            print(f"Chunks: {best.chunk_count} (avg {best.avg_chunk_tokens:.0f} tokens)")
            print(f"Total Cost: ${best.total_cost_usd:.4f}")

        print("\n" + "=" * 70)
        print(f"\n📊 View interactive dashboard: results/dashboard.html")
        print("=" * 70 + "\n")

    def generate_all(self, result: BenchmarkResult) -> dict[str, Path]:
        """Generate all report formats."""
        paths = {
            "json": self.save_json(result),
            "csv": self.save_csv(result),
        }

        best_path = self.save_best_config(result)
        if best_path:
            paths["best_config"] = best_path

        self.print_summary(result)

        return paths
