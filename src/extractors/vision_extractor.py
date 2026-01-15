"""Vision-based PDF extractor using GPT-4o."""

import base64
import io
from pathlib import Path

from openai import OpenAI

from src.models import Document
from .base import Extractor


class VisionExtractor(Extractor):
    """
    Vision-based PDF extraction using GPT-4o.

    Best for: Scanned documents, complex layouts, charts and diagrams.
    Converts pages to images and uses multimodal LLM for text extraction.
    More expensive but handles any layout.
    """

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.client = OpenAI()

    @property
    def name(self) -> str:
        return "vision"

    def _extract(self, pdf_path: Path) -> Document:
        from pdf2image import convert_from_path

        images = convert_from_path(str(pdf_path), dpi=150)
        pages = []
        total_tokens = 0

        for i, image in enumerate(images):
            # Convert image to base64
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            image_b64 = base64.b64encode(buffer.getvalue()).decode()

            # Extract text using vision model
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Extract all text from this document page. "
                                    "Preserve the structure including headers, paragraphs, lists, and tables. "
                                    "For tables, format them as markdown tables. "
                                    "Output only the extracted text, no commentary."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=4096,
            )

            page_text = response.choices[0].message.content or ""
            pages.append(page_text)
            total_tokens += response.usage.total_tokens if response.usage else 0

        return Document(
            source_path=str(pdf_path),
            content="\n\n---\n\n".join(pages),
            pages=pages,
            metadata={
                "format": "markdown",
                "vision_model": self.model,
                "total_tokens": total_tokens,
            },
        )
