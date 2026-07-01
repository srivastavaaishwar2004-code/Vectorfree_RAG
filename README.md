# Local PageIndex RAG

A local, vector-free RAG pipeline inspired by PageIndex.
No embeddings database, no ChromaDB, and no external API calls are required.

Built during the MNNIT Allahabad CSE internship, June 2026.

## How It Works

Instead of chunking documents and doing vector similarity search, this pipeline builds a hierarchical tree of each paper's sections and uses a local LLM to reason about relevant sections.

```text
PDF -> pdftext/marker -> structured Markdown -> header parser -> node tree
                                                           |
                                      qwen2-math:7b summarizes each node
                                                           |
                                             tree_store/<paper_id>.json
```

At query time:

```text
question -> paper selector -> tree search -> node extractor
                                      |
                       optional BGE reranker -> top nodes
                                      |
             qwen2-math:7b -> structured response
```

The answer is formatted with:

- Abstract
- Exact Answer
- Introduction
- Research Gap

## Project Structure

```text
tree_builder.py        ingestion: PDF -> tree JSON
query_pipeline.py      query: question -> structured response
evaluator.py           LLM-as-judge evaluation
eval_questions.json    sample evaluation questions
requirements.txt       Python dependencies
prerequisites/         setup notes for Python, Ollama, and reranker

research_papers/       local input PDFs, ignored by git
parsed_md_output/      generated Markdown, ignored by git
tree_store/            generated tree JSON, ignored by git
db/                    generated indexes and tracker, ignored by git
```

## Stack

| Component      | Tool                     |
|----------------|--------------------------|
| PDF extraction | pdftext or marker        |
| Chunking       | section tree nodes       |
| Vector store   | none                     |
| Retrieval      | lexical and tree search  |
| Reranker       | BAAI/bge-reranker-large  |
| LLM            | qwen2-math:7b via Ollama |
| Tracker        | MD5 JSON tracker         |

## Setup

See `prerequisites/` for the full setup checklist, model list, and Windows helper script.

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Make sure Ollama is running with `qwen2-math:7b`:

```bash
ollama pull qwen2-math:7b
ollama serve
```

## Usage

### 1. Ingest Papers

Place PDFs in `research_papers/`, then run:

```bash
python tree_builder.py
```

Optional: point to a different directory:

```bash
python tree_builder.py --papers_dir /path/to/pdfs
```

### 2. Query

Interactive mode:

```bash
python query_pipeline.py
```

Single query:

```bash
python query_pipeline.py --query "How do UAV swarms achieve consensus?"
```

Use lexical fallback when the cross-encoder dependency is unavailable or too heavy:

```bash
python query_pipeline.py --query "How do UAV swarms achieve consensus?" --no_cross_encoder
```

### 3. Evaluate

Add questions to `eval_questions.json`, then run:

```bash
python evaluator.py --eval_set eval_questions.json
```

## Notes

- Generated folders and local PDFs are intentionally ignored by git to keep the repository lightweight.
- Full answering and evaluation require a running local Ollama server.
- `sentence-transformers` is only needed for cross-encoder reranking; use `--no_cross_encoder` for the lexical fallback path.
