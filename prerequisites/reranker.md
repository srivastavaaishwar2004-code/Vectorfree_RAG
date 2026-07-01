# Reranker

The query pipeline supports two reranking modes.

## Cross-Encoder Reranker

Default model:

```text
BAAI/bge-reranker-large
```

Python package:

```bash
pip install sentence-transformers
```

This gives better reranking quality but downloads a large model on first use and may be slow on CPU-only machines.

## Lexical Fallback

Use this mode when `sentence-transformers` is not installed, when the model download is unavailable, or when you want a faster local smoke test:

```bash
python query_pipeline.py --query "How do UAV swarms achieve consensus?" --no_cross_encoder
```

You can also disable it by environment variable:

```bash
set USE_CROSS_ENCODER=0
```
