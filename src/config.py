"""Configuration management for the benchmark."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List

import yaml


@dataclass
class OpenAIConfig:
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"


@dataclass
class ExtractorConfig:
    name: str
    enabled: bool = True


@dataclass
class ChunkerConfig:
    name: str
    type: str
    enabled: bool = True
    chunk_size: int = 512
    overlap: int = 77
    separators: list[str] | None = None
    breakpoint_threshold: float = 0.5


@dataclass
class RetrievalConfig:
    top_k: int = 5


@dataclass
class BenchmarkConfig:
    """Complete benchmark configuration."""

    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    extractors: list[ExtractorConfig] = field(default_factory=list)
    chunkers: list[ChunkerConfig] = field(default_factory=list)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    results_dir: Path = field(default_factory=lambda: Path("./results"))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkConfig":
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        # Resolve environment variables in API key if present
        if "openai" in data and "api_key" in data["openai"]:
            api_key = data["openai"]["api_key"]
            if api_key.startswith("${") and api_key.endswith("}"):
                env_var = api_key[2:-1]
                data["openai"]["api_key"] = os.environ.get(env_var, "")

        config = cls()

        if "openai" in data:
            config.openai = OpenAIConfig(
                embedding_model=data["openai"].get("embedding_model", "text-embedding-3-small"),
                llm_model=data["openai"].get("llm_model", "gpt-4o-mini"),
            )

        if "extractors" in data:
            config.extractors = [
                ExtractorConfig(name=e["name"], enabled=e.get("enabled", True))
                for e in data["extractors"]
            ]

        if "chunkers" in data:
            config.chunkers = []
            for name, params in data["chunkers"].items():
                config.chunkers.append(
                    ChunkerConfig(
                        name=name,
                        type=params.get("type", "fixed"),
                        enabled=params.get("enabled", True),
                        chunk_size=params.get("chunk_size", 512),
                        overlap=params.get("overlap", 77),
                        separators=params.get("separators"),
                        breakpoint_threshold=params.get("breakpoint_threshold", 0.5),
                    )
                )

        if "retrieval" in data:
            config.retrieval = RetrievalConfig(top_k=data["retrieval"].get("top_k", 5))

        if "data_dir" in data:
            config.data_dir = Path(data["data_dir"])

        if "results_dir" in data:
            config.results_dir = Path(data["results_dir"])

        return config

    @classmethod
    def default(cls) -> "BenchmarkConfig":
        """Create default configuration."""
        return cls(
            openai=OpenAIConfig(),
            extractors=[
                ExtractorConfig(name="docling"),
            ],
            chunkers=[
                ChunkerConfig(name="fixed_256", type="fixed", chunk_size=256, overlap=26),
                ChunkerConfig(name="fixed_512", type="fixed", chunk_size=512, overlap=77),
                ChunkerConfig(name="fixed_1024", type="fixed", chunk_size=1024, overlap=154),
                ChunkerConfig(name="recursive", type="recursive", chunk_size=512),
                ChunkerConfig(name="semantic", type="semantic", breakpoint_threshold=0.5),
                ChunkerConfig(name="page", type="page"),
                ChunkerConfig(name="hybrid", type="hybrid", chunk_size=512),
            ],
            retrieval=RetrievalConfig(top_k=5),
        )
