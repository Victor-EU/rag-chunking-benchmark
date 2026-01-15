# RAG Chunking Benchmark

A systematic benchmark comparing text chunking strategies for Retrieval-Augmented Generation (RAG) systems.

## Why This Matters

Chunking is one of the most critical yet underexplored decisions in RAG pipelines. How you split documents directly impacts:

- **Retrieval accuracy** - Can the system find the right information?
- **Answer quality** - Does the LLM have enough context to answer correctly?
- **Cost efficiency** - Are you embedding/storing unnecessary tokens?
- **Latency** - How fast can you retrieve relevant chunks?

Despite its importance, most RAG implementations use default chunking settings without benchmarking. This project provides empirical data to make informed decisions.

## What We Tested

### Chunking Strategies

| Strategy | Description | How It Works |
|----------|-------------|--------------|
| **Fixed 256** | Small fixed-size chunks | Split text every ~256 tokens (~200 words) |
| **Fixed 512** | Medium fixed-size chunks | Split text every ~512 tokens (~400 words) |
| **Fixed 1024** | Large fixed-size chunks | Split text every ~1024 tokens (~800 words) |
| **Recursive** | Structure-aware splitting | Hierarchically split by paragraphs → sentences → words |
| **Semantic** | AI-powered boundaries | Use embeddings to detect topic shifts |
| **Hybrid** | Combined approach | Semantic boundaries + recursive splitting within |

### Evaluation Metrics (RAGAS Framework)

- **Faithfulness** - Are answers grounded in retrieved context? (no hallucination)
- **Answer Relevancy** - Does the answer address the question?
- **Context Precision** - Is retrieved context relevant to the question?
- **Context Recall** - Does retrieved context contain the ground truth?

### Test Dataset

- **Apple 2025 Annual Report** (80 pages) - Financial tables, structured data
- **Competitive Strategy by Michael Porter** (422 pages, scanned) - Dense academic text
- **40 test questions** across 5 categories:
  - Factual lookup
  - Multi-hop reasoning
  - Table/numerical queries
  - Summarization
  - Needle-in-haystack

## Results

### Rankings by Composite Score

| Rank | Strategy | Composite | Faithfulness | Relevancy | Precision | Recall | Cost |
|------|----------|-----------|--------------|-----------|-----------|--------|------|
| 🥇 | **Fixed 512** | **0.8775** | 0.9096 | 0.8558 | 0.8143 | 0.9250 | $0.023 |
| 🥈 | Fixed 1024 | 0.8726 | 0.9271 | 0.8680 | 0.7452 | 0.9250 | $0.038 |
| 🥉 | Semantic | 0.8686 | 0.9420 | 0.8703 | 0.7038 | 0.9208 | $0.012 |
| 4 | Hybrid | 0.8647 | 0.9635 | 0.8398 | 0.7310 | 0.8875 | $0.017 |
| 5 | Fixed 256 | 0.8593 | 0.8728 | 0.8768 | 0.7596 | 0.9125 | $0.015 |
| 6 | Recursive | 0.8508 | 0.9234 | 0.8344 | 0.7172 | 0.9000 | $0.017 |

### Key Findings

#### 1. Simple Wins: Fixed 512 is the Best Overall Strategy

The simplest approach—splitting text into fixed 512-token chunks—outperformed sophisticated semantic and hybrid methods. This challenges the assumption that "smarter" chunking is always better.

**Why it works:**
- Consistent chunk sizes create predictable embedding spaces
- 512 tokens (~400 words) balances context completeness with retrieval precision
- No risk of AI-based chunking making poor boundary decisions

#### 2. Larger Chunks ≠ Better Results

| Chunk Size | Composite Score | Context Precision |
|------------|-----------------|-------------------|
| 256 tokens | 0.8593 | 0.7596 |
| 512 tokens | **0.8775** | **0.8143** |
| 1024 tokens | 0.8726 | 0.7452 |

The 512-token sweet spot provides enough context without diluting relevance.

#### 3. Semantic Chunking: High Faithfulness, Lower Precision

Semantic chunking achieved the **highest faithfulness (0.942)** but lower context precision (0.7038). It creates many small chunks (avg 72 tokens) that preserve meaning but may miss broader context.

**Best for:** Knowledge bases requiring high factual accuracy
**Trade-off:** May need more chunks retrieved (higher k) to get complete answers

#### 4. Hybrid Has Highest Faithfulness But Lower Recall

Hybrid chunking scored **0.9635 faithfulness** (highest) but only 0.8875 recall. The semantic boundaries sometimes fragment related information.

#### 5. Cost Efficiency

| Strategy | Total Cost | Cost per Question |
|----------|------------|-------------------|
| Semantic | $0.012 | $0.0003 |
| Fixed 256 | $0.015 | $0.0004 |
| Hybrid | $0.017 | $0.0004 |
| Recursive | $0.017 | $0.0004 |
| Fixed 512 | $0.023 | $0.0006 |
| Fixed 1024 | $0.038 | $0.0010 |

Semantic chunking is cheapest due to smaller chunks, but fixed 512 offers the best quality-to-cost ratio.

## Recommendations

### For General RAG Applications
**Use Fixed 512 tokens** with 50-100 token overlap. It's simple, effective, and requires no tuning.

### For High-Accuracy Requirements
**Use Semantic chunking** if faithfulness is critical and you can retrieve more chunks (k=10+).

### For Cost-Sensitive Applications
**Use Semantic chunking** - it creates smaller chunks, reducing embedding and storage costs.

### For Complex Documents
**Use Recursive chunking** - it respects document structure (headings, paragraphs).

## Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/Victor-EU/rag-chunking-benchmark.git
cd rag-chunking-benchmark

# Install dependencies
pip install -r requirements.txt
```

### Running the Benchmark

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# Run the benchmark
python run_benchmark.py
```

### Viewing Results

Open `results/dashboard.html` in your browser to see the interactive dashboard.

## Project Structure

```
rag-chunking-benchmark/
├── data/
│   ├── pdfs/           # Test PDF documents
│   └── questions/      # Test questions (JSON)
├── src/
│   ├── extractors/     # PDF extraction (Docling)
│   ├── chunkers/       # Chunking strategies
│   ├── vector_store.py # ChromaDB + OpenAI embeddings
│   ├── evaluator.py    # RAGAS evaluation
│   ├── pipeline.py     # Benchmark orchestration
│   └── reporter.py     # Results generation
├── results/
│   ├── dashboard.html  # Interactive results dashboard
│   ├── benchmark_results.json
│   └── benchmark_summary.csv
├── config.yaml         # Benchmark configuration
├── run_benchmark.py    # Entry point
└── requirements.txt
```

## Configuration

Edit `config.yaml` to customize:

```yaml
extractors:
  - name: "docling"
    enabled: true

chunkers:
  - name: "fixed_256"
    type: "fixed"
    chunk_size: 256
    overlap: 50
    enabled: true
  # ... more chunkers

retrieval:
  top_k: 5

openai:
  embedding_model: "text-embedding-3-small"
  llm_model: "gpt-4o-mini"
```

## Technology Stack

- **PDF Extraction**: [Docling](https://github.com/DS4SD/docling) (with OCR support)
- **Embeddings**: OpenAI text-embedding-3-small
- **Vector Store**: ChromaDB (in-memory)
- **Evaluation**: [RAGAS](https://docs.ragas.io/) framework
- **LLM Judge**: GPT-4o-mini

## Limitations

- Tested on 2 documents (502 total pages)
- English language only
- Single embedding model (text-embedding-3-small)
- Fixed retrieval k=5

## Future Work

- [ ] Test more embedding models (Cohere, Voyage, local models)
- [ ] Add more document types (code, HTML, markdown)
- [ ] Test different retrieval k values
- [ ] Add reranking comparison
- [ ] Multi-language support

## License

MIT License - feel free to use and modify.

## Acknowledgments

- [RAGAS](https://docs.ragas.io/) for the evaluation framework
- [Docling](https://github.com/DS4SD/docling) for PDF extraction
- [LangChain](https://langchain.com/) for chunking utilities

---

**TL;DR**: Just use **fixed 512-token chunks** with overlap. Simple beats complex.
