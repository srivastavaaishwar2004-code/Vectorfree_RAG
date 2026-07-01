# Prerequisites

This folder documents the local tools and models needed to run the Local PageIndex RAG pipeline.

## Required

- Python 3.10 or newer
- Ollama
- Ollama model: `qwen2-math:7b`
- Python packages listed in `python-requirements.txt`

## Optional

- `sentence-transformers` for BGE cross-encoder reranking
- `marker-pdf` for higher-quality PDF extraction

The project can still run retrieval with lexical reranking by passing `--no_cross_encoder`.

## Quick Setup

From the repository root:

```bash
python -m venv myenv
myenv\Scripts\activate
pip install -r prerequisites/python-requirements.txt
ollama pull qwen2-math:7b
```

Start Ollama before ingestion, querying, or evaluation:

```bash
ollama serve
```

Then test the command-line entry points:

```bash
python tree_builder.py --help
python query_pipeline.py --help
python evaluator.py --help
```

## Smoke Test

After you have generated `tree_store/` and `db/global_index.json`, run:

```bash
python query_pipeline.py --query "How do UAV swarms achieve consensus?" --no_cross_encoder
```

If the final LLM response is slow, first verify that Ollama is running and that `qwen2-math:7b` is available:

```bash
ollama list
```
