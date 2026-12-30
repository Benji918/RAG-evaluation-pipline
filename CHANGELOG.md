# Changelog

Notable changes to this project are documented here.

## [Unreleased]

### Added

- Kaggle anime catalog download, structured document chunking, and attributed PDF export.
- Persistent LangChain-Chroma vector storage and an interactive cited anime assistant.
- Independent Anime Persona QA `test` split for evaluation instead of reusing knowledge-base rows.
- Retrieval title hit@k, groundedness, and citation-validity evaluation metrics.
- CSV and chart reporting for per-question results and aggregate scores.
- Nested Langfuse traces, versioned prompt loading, benchmark dataset synchronization, and experiments.
- CircleCI artifacts for the generated PDF, CSV, chart, and raw RAG results.
- `.env.example` and comprehensive project setup, usage, evaluation, and data-attribution docs.
- Authenticated Hugging Face benchmark downloads using `HF_TOKEN`.
- CircleCI dependency installation through `uv sync --locked`.
- Clear CircleCI validation for loopback Langfuse URLs and support for `LANGFUSE_HOST`.
- Optional Langfuse tracing and remote experiments, disabled by default in CircleCI.

### Changed

- Switched model and embedding providers to Alibaba's OpenAI-compatible endpoint.
- Replaced the FAISS/Dolly evaluation flow with a persistent Chroma anime RAG pipeline.
- Updated CircleCI to install from `pyproject.toml` and run on Python 3.13.
- Switched local embeddings to lightweight `sentence-transformers/all-MiniLM-L6-v2`, cached Hugging Face models in CircleCI, and raised the evaluation step's no-output timeout to 30 minutes.
- Limited runs to 5 held-out questions (5 chat + 5 judge LLM calls = 10 total) through the evaluator cap and default query sample size.
- Fixed Langfuse dataset fetching to use the API's maximum page size of 100 instead of 1000.
