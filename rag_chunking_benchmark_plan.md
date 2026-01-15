# RAG Chunking Benchmark Plan

## Executive Summary

This document outlines a comprehensive benchmarking system to evaluate different chunking strategies for RAG (Retrieval-Augmented Generation) systems. The benchmark will test PDF extraction methods combined with various chunking approaches, measured using industry-standard RAGAS metrics.

---

## Part 1: Research Findings

### Current Best Practices (2025)

#### Chunking Strategies Ranked by Industry Adoption

| Strategy | Recall Performance | Compute Cost | Best For |
|----------|-------------------|--------------|----------|
| **Semantic Chunking** | +70% improvement | High (requires embeddings per sentence) | Knowledge bases, technical docs |
| **Recursive Character** | 85-90% recall | Low | General-purpose (recommended default) |
| **Page-Level** | Highest avg accuracy (0.648) | Low | Structured documents |
| **Fixed-Size (512 tokens)** | 0.603-0.645 accuracy | Lowest | Prototyping |

#### Key Findings from NVIDIA Benchmark (2024)
- Page-level chunking achieved highest average accuracy (0.648) with lowest variance
- Extreme chunk sizes (128 or 2048 tokens) consistently underperformed
- Optimal range: 256-1024 tokens depending on document type
- **Up to 9% recall gap** between best and worst chunking strategies

#### PDF Extraction Tools Comparison

| Tool | Complex Tables | Speed | Structure | Recommendation |
|------|---------------|-------|-----------|----------------|
| **Docling** | 97.9% accuracy | Linear scaling | Excellent | Enterprise/complex docs |
| **PyMuPDF/pymupdf4llm** | Good | Fastest (0.12s) | Good markdown | General purpose |
| **LlamaParse** | Column issues | ~6s fixed | Poor | Simple documents |
| **Unstructured** | 75% accuracy | 51-141s | Variable | Semantic chunking |

---

## Part 2: Benchmark Design

### 2.1 Test Variables

#### A. PDF Extraction Methods (4 variants)
```
1. pymupdf4llm (fast, markdown output)
2. Docling (best for tables/structure)
3. Unstructured (semantic partitioning)
4. Vision-based (GPT-4o page screenshots) - for complex layouts
```

#### B. Chunking Strategies (7 variants)
```
1. Fixed-Size: 256 tokens, 10% overlap
2. Fixed-Size: 512 tokens, 15% overlap
3. Fixed-Size: 1024 tokens, 15% overlap
4. Recursive Character: 512 tokens, paragraph→sentence hierarchy
5. Semantic Chunking: embedding similarity breakpoints
6. Page-Level: one chunk per page
7. Hybrid: structure-aware + semantic fallback
```

#### C. Embedding Model
```
OpenAI text-embedding-3-small (1536 dimensions)
- Cost-effective for benchmarking
- Well-documented performance
```

### 2.2 Test Matrix

Total combinations: **4 extractors × 7 chunking strategies = 28 configurations**

Each configuration will be tested against the same question set to ensure fair comparison.

---

## Part 3: Evaluation Metrics (RAGAS Framework)

### 3.1 Primary Metrics

| Metric | What It Measures | Score Range |
|--------|------------------|-------------|
| **Faithfulness** | Are answers factually grounded in retrieved context? | 0-1 |
| **Answer Relevancy** | How pertinent is the answer to the question? | 0-1 |
| **Context Precision** | Are relevant chunks ranked higher? | 0-1 |
| **Context Recall** | Does retrieved context contain all needed info? | 0-1 |

### 3.2 Secondary Metrics

| Metric | Purpose |
|--------|---------|
| **Retrieval Latency** | Time to retrieve top-k chunks (ms) |
| **Token Efficiency** | Tokens used per successful answer |
| **Chunk Count** | Total chunks generated per document |
| **Cost per Query** | OpenAI API cost (embedding + LLM) |

### 3.3 Composite Score

```
RAG_Score = (0.3 × Faithfulness) + (0.3 × Answer_Relevancy) +
            (0.2 × Context_Precision) + (0.2 × Context_Recall)
```

---

## Part 4: Implementation Architecture

### 4.1 System Components

```
┌─────────────────────────────────────────────────────────────────┐
│                     BENCHMARK ORCHESTRATOR                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │ PDF Loader   │───▶│  Extractor   │───▶│   Chunker    │       │
│  │              │    │  (4 types)   │    │  (7 types)   │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                 │                │
│                                                 ▼                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Results    │◀───│  Evaluator   │◀───│  Vector DB   │       │
│  │   (JSON)     │    │   (RAGAS)    │    │  (ChromaDB)  │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                             ▲                                    │
│                             │                                    │
│                      ┌──────────────┐                           │
│                      │   QA Test    │                           │
│                      │    Set       │                           │
│                      └──────────────┘                           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 Technology Stack

```python
# Core dependencies
dependencies = {
    "pdf_extraction": ["pymupdf4llm", "docling", "unstructured"],
    "chunking": ["langchain", "chonkie", "llama-index"],
    "embeddings": ["openai"],
    "vector_store": ["chromadb"],
    "evaluation": ["ragas"],
    "llm": ["openai"],  # GPT-4o-mini for RAGAS judge
}
```

### 4.3 Directory Structure

```
rag_benchmark/
├── data/
│   ├── pdfs/                    # Your PDF files
│   └── questions/               # Test questions (JSON)
├── src/
│   ├── extractors/
│   │   ├── pymupdf_extractor.py
│   │   ├── docling_extractor.py
│   │   ├── unstructured_extractor.py
│   │   └── vision_extractor.py
│   ├── chunkers/
│   │   ├── fixed_chunker.py
│   │   ├── recursive_chunker.py
│   │   ├── semantic_chunker.py
│   │   ├── page_chunker.py
│   │   └── hybrid_chunker.py
│   ├── pipeline.py              # Main orchestration
│   ├── evaluator.py             # RAGAS evaluation
│   └── utils.py
├── results/
│   └── benchmark_results.json
├── config.yaml
├── requirements.txt
└── run_benchmark.py
```

---

## Part 5: Test Question Design

### 5.1 Question Categories

For each PDF, create questions across these categories:

| Category | Example | Tests |
|----------|---------|-------|
| **Factual Lookup** | "What is the revenue for Q3?" | Retrieval precision |
| **Multi-hop** | "Compare X in section A vs section B" | Context completeness |
| **Table Query** | "What's the value in row 3, column 2?" | Extraction quality |
| **Summarization** | "Summarize the key findings" | Chunk coherence |
| **Needle-in-haystack** | Specific fact buried in document | Retrieval recall |

### 5.2 Question Format

```json
{
  "questions": [
    {
      "id": "q1",
      "question": "What was the total revenue reported?",
      "category": "factual_lookup",
      "ground_truth": "The total revenue was $5.2 million",
      "source_page": 3,
      "difficulty": "easy"
    }
  ]
}
```

### 5.3 Recommended Question Count

- **Minimum**: 20 questions per PDF
- **Ideal**: 50 questions per PDF (10 per category)
- **Question sources**: Manual creation + LLM-generated (validated)

---

## Part 6: Implementation Steps

### Phase 1: Setup (Day 1)

```bash
# 1. Create project structure
mkdir -p rag_benchmark/{data/pdfs,data/questions,src/{extractors,chunkers},results}

# 2. Install dependencies
pip install pymupdf4llm docling unstructured langchain chromadb ragas openai chonkie

# 3. Set environment
export OPENAI_API_KEY="your-key-here"
```

### Phase 2: PDF Processing (Day 2)

1. Place your PDFs in `data/pdfs/`
2. Run extraction benchmark:
   ```python
   # Test each extractor on same PDFs
   # Measure: time, text quality, table accuracy
   ```
3. Generate ground-truth test questions for each PDF

### Phase 3: Chunking & Indexing (Day 3)

For each PDF × Extractor × Chunker combination:
1. Extract text
2. Apply chunking strategy
3. Generate embeddings (OpenAI)
4. Store in ChromaDB (separate collection per config)

### Phase 4: Evaluation (Day 4)

```python
# For each configuration:
for extractor in extractors:
    for chunker in chunkers:
        # 1. Retrieve top-k chunks for each question
        # 2. Generate answer with LLM
        # 3. Compute RAGAS metrics
        # 4. Log results
```

### Phase 5: Analysis (Day 5)

1. Aggregate results into comparison tables
2. Generate visualizations (heatmaps, bar charts)
3. Statistical significance testing
4. Write findings report

---

## Part 7: Expected Deliverables

### 7.1 Output Files

| File | Contents |
|------|----------|
| `results/raw_results.json` | All metrics per configuration |
| `results/summary.csv` | Aggregated scores |
| `results/best_config.json` | Top performing configuration |
| `results/charts/` | Visualization images |

### 7.2 Key Comparisons

1. **Extractor Comparison**: Which PDF parser produces best RAG results?
2. **Chunk Size Sweep**: 256 vs 512 vs 1024 tokens
3. **Strategy Comparison**: Semantic vs Recursive vs Page-level
4. **Cost-Performance Tradeoff**: Best results per dollar spent

---

## Part 8: Configuration File

```yaml
# config.yaml
openai:
  api_key: ${OPENAI_API_KEY}
  embedding_model: "text-embedding-3-small"
  llm_model: "gpt-4o-mini"  # For RAGAS evaluation

extractors:
  - name: "pymupdf"
    enabled: true
  - name: "docling"
    enabled: true
  - name: "unstructured"
    enabled: true
  - name: "vision"
    enabled: false  # Enable if needed

chunkers:
  fixed_256:
    type: "fixed"
    chunk_size: 256
    overlap: 26
  fixed_512:
    type: "fixed"
    chunk_size: 512
    overlap: 77
  fixed_1024:
    type: "fixed"
    chunk_size: 1024
    overlap: 154
  recursive:
    type: "recursive"
    chunk_size: 512
    separators: ["\n\n", "\n", ". ", " "]
  semantic:
    type: "semantic"
    breakpoint_threshold: 0.5
  page:
    type: "page"
  hybrid:
    type: "hybrid"
    primary: "recursive"
    fallback: "semantic"

retrieval:
  top_k: 5

evaluation:
  metrics:
    - faithfulness
    - answer_relevancy
    - context_precision
    - context_recall
```

---

## Part 9: Quick Start Script

```python
#!/usr/bin/env python3
"""run_benchmark.py - Main entry point"""

import os
from pathlib import Path

# Minimal working example
def main():
    # 1. Load config
    # 2. For each PDF in data/pdfs/
    #    For each extractor:
    #        For each chunker:
    #            - Extract text
    #            - Chunk text
    #            - Embed and store
    #            - Run QA evaluation
    #            - Record metrics
    # 3. Generate report
    pass

if __name__ == "__main__":
    main()
```

---

## Part 10: Success Criteria

### Benchmark is successful when:

- [ ] All 28 configurations tested
- [ ] Each configuration evaluated on same question set
- [ ] RAGAS metrics computed for all configurations
- [ ] Statistical significance calculated for top performers
- [ ] Clear winner identified (or trade-offs documented)
- [ ] Reproducible results with documented methodology

### Expected Insights:

1. **Optimal chunk size** for your specific documents
2. **Best extractor** for your PDF types
3. **Semantic vs Recursive** clear winner for your use case
4. **Cost-performance curve** to inform production decisions

---

## References

- [NVIDIA Chunking Benchmark](https://developer.nvidia.com/blog/finding-the-best-chunking-strategy-for-accurate-ai-responses/)
- [Firecrawl Chunking Strategies 2025](https://www.firecrawl.dev/blog/best-chunking-strategies-rag-2025)
- [RAGAS Documentation](https://docs.ragas.io/)
- [Weaviate Chunking Guide](https://weaviate.io/blog/chunking-strategies-for-rag)
- [PDF Extraction Benchmark](https://procycons.com/en/blogs/pdf-data-extraction-benchmark/)
- [PyMuPDF RAG Integration](https://pymupdf.readthedocs.io/en/latest/rag.html)
- [Docling Documentation](https://github.com/DS4SD/docling)
