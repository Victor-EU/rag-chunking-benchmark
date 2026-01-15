"""Base class for PDF extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time

import structlog

from src.models import Document

logger = structlog.get_logger()


class Extractor(ABC):
    """Abstract base class for PDF text extraction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this extractor."""
        pass

    @abstractmethod
    def _extract(self, pdf_path: Path) -> Document:
        """Internal extraction implementation."""
        pass

    def extract(self, pdf_path: Path) -> Document:
        """
        Extract text content from a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Document containing extracted text and metadata.

        Raises:
            FileNotFoundError: If PDF does not exist.
            ExtractionError: If extraction fails.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("extracting_pdf", extractor=self.name, path=str(pdf_path))
        start_time = time.perf_counter()

        try:
            document = self._extract(pdf_path)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            document.metadata["extraction_time_ms"] = elapsed_ms
            document.metadata["extractor"] = self.name

            logger.info(
                "extraction_complete",
                extractor=self.name,
                pages=document.page_count,
                chars=len(document.content),
                time_ms=round(elapsed_ms, 2),
            )
            return document

        except Exception as e:
            logger.error("extraction_failed", extractor=self.name, error=str(e))
            raise ExtractionError(f"{self.name} failed on {pdf_path}: {e}") from e


class ExtractionError(Exception):
    """Raised when PDF extraction fails."""

    pass
