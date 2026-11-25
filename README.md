# tr-rag-index

How much do indexing decisions (chunking, Turkish-aware sparse retrieval, embedding model, contextual
retrieval / late chunking, reranker) matter for RAG on long, native Turkish documents? Every comparison is
paired and tested for significance.

- Design: [docs/design.md](docs/design.md) (in Turkish)
- Current plan: [PLAN-M0.md](PLAN-M0.md)

## Setup

```
uv sync
uv run python scripts/download_data.py
uv run pytest
```

## Data and licenses

- Code: Apache-2.0.
- **D1, RAGTurk Wikipedia part** (`metunlp/ragturk`): CC-BY-NC-SA-4.0. Evaluation data derived from it
  (splits, gold spans) is also **NC-SA** and for research use only.
- **D2, Turkish legislation** (`hasankursun/turkish-legislation-corpus`): CC-BY-4.0. Official texts are
  outside copyright under FSEK art. 31.
- Raw data is not committed. `scripts/download_data.py` pins each source to a revision and writes
  `data/MANIFEST.json` with sha256 hashes.
