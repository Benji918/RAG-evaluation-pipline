# 🎌 Anime RAG Evaluation Pipeline

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/)
[![CircleCI](https://circleci.com/gh/Benji918/RAG-evaluation-pipline.svg?style=svg)](https://circleci.com/gh/Benji918/RAG-evaluation-pipline)

An anime question-answering and recommendation assistant powered by a persistent
LangChain-Chroma vector store, Alibaba OpenAI-compatible models, and Langfuse
tracing and experiments.

The project deliberately separates its **knowledge base** from its **evaluation
benchmark**:

| Purpose | Dataset | Usage |
| --- | --- | --- |
| RAG knowledge base | [AiMi Anime RAG and Receipts Dataset Sample](https://www.kaggle.com/datasets/divyanshusingh369/aimi-anime-rag-and-receipts-dataset-sample) | Indexed into Chroma and exported as a cited PDF catalog |
| Held-out evaluator benchmark | [Anime Persona QA](https://huggingface.co/datasets/IkSin/anime-persona-qa), `test` split | Supplies independent character-description questions and expected answers; it is never added to the RAG knowledge base |

## ✨ Features

- 🔎 Semantic retrieval over anime titles, synopses, tags, staff, and ratings.
- 💬 Interactive question answering and catalog-grounded recommendations.
- 📚 A generated `anime_catalog_sample.pdf` with source IDs and dataset attribution.
- 🔗 Answers cite retrieved catalog records, for example `[ANIME-00001]`.
- 🧪 A held-out Anime Persona QA test split, separate from the indexed catalog.
- 📏 Retrieval title hit@k, answer groundedness, and citation-validity metrics.
- 📊 Per-question CSV results and a summary chart.
- 🧠 Alibaba chat and judge models with local `sentence-transformers/all-MiniLM-L6-v2` embeddings via Sentence Transformers.
- 📈 Nested Langfuse traces for retrieval, answer generation, and groundedness judging.
- 🗂️ Versioned Langfuse prompts, dataset items, experiments, and scores.
- ⚙️ CircleCI evaluation with generated reports stored as build artifacts.

## 🏗️ Pipeline

```text
Kaggle anime catalog (Parquet)
        │
        ├── attributed PDF: artifacts/anime_catalog_sample.pdf
        └── records → chunks → local Sentence Transformers embeddings → persistent Chroma
                                                  │
Held-out Anime Persona QA test split ── question ─┤
                                                  ├── retrieved sources
                                                  └── cited answer / recommendation
                                                         │
                                                         ├── groundedness judge
                                                         ├── CSV and chart
                                                         └── Langfuse dataset experiment
```

The Kaggle catalog is the **only** corpus indexed for answering. The evaluator
loads the independent Hugging Face `test` split; its question/description pairs
are not inserted into Chroma. The benchmark contains natural-language searches
for anime characters and their expected character descriptions. Because its
scope is character-focused while the Kaggle sample is an anime metadata catalog,
some questions may not have enough supporting detail in the corpus. Low
groundedness or title-retrieval scores are useful signals of that coverage gap,
not proof that the benchmark answer is incorrect.

## 🚀 Quick start

### Requirements

- Python 3.13 or newer
- A Kaggle API token (for dataset download)
- An Alibaba Model Studio / MaaS API key
- Optional but recommended: a Langfuse project and project API keys

### Install

```bash
git clone https://github.com/Benji918/RAG-evaluation-pipline.git
cd RAG-evaluation-pipline
uv sync --locked
cp .env.example .env
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed.
`uv sync --locked` creates the project environment and installs the exact
versions from `uv.lock`. Put your credentials in `.env`. Never commit it; it
is ignored by Git.

### Configure

| Variable | Required | Purpose |
| --- | :---: | --- |
| `ALIBABA_API_KEY` | Yes | Alibaba OpenAI-compatible API credential |
| `ALIBABA_BASE_URL` | No | Defaults to the MaaS endpoint supplied for this project |
| `RAG_MODEL` | No | Chat model name; defaults to `qwen-plus` |
| `EMBEDDING_MODEL_NAME` | No | Local Sentence Transformers model; defaults to `sentence-transformers/all-MiniLM-L6-v2` |
| `RAG_JUDGE_MODEL` | No | Groundedness judge model; defaults to `RAG_MODEL` |
| `KAGGLE_TOKEN` | Yes | Kaggle API token used by KaggleHub |
| `HF_TOKEN` | Recommended | Hugging Face Hub token, passed to `datasets.load_dataset` for authenticated benchmark downloads and higher rate limits |
| `LANGFUSE_ENABLED` | No | Set to `false` to disable Langfuse; defaults to enabled when keys are configured |
| `LANGFUSE_PUBLIC_KEY` | For Langfuse | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | For Langfuse | Langfuse project secret key |
| `LANGFUSE_BASE_URL` | For Langfuse | Langfuse host, for example `https://cloud.langfuse.com` |
| `LANGFUSE_PROMPT_LABEL` | No | Prompt deployment label; defaults to `production` |
| `DOCUMENTS_SAMPLE_SIZE` | No | Number of catalog rows to index; defaults to `500` |
| `QUERY_SAMPLE_SIZE` | No | Number of held-out test questions; defaults to `5` (5 chat + 5 judge LLM calls) |
| `RETRIEVAL_TOP_K` | No | Number of Chroma records to retrieve; defaults to `5` |
| `ARTIFACTS_DIR` | No | Generated PDF, database, CSV, chart, and JSON directory |

The chat and groundedness judge use Alibaba's OpenAI-compatible chat endpoint.
Embeddings use `sentence-transformers/all-MiniLM-L6-v2` locally through Sentence
Transformers; the ~90 MB model is downloaded from Hugging Face on first use and
cached in `~/.cache/huggingface/hub`. Set `HF_TOKEN` to authenticate that
download and reduce anonymous Hub rate limits. Inference runs on CPU unless a
supported accelerator is available; a larger `EMBEDDING_MODEL_NAME` can be set
via CircleCI pipeline parameters or the environment, at the cost of slower CPU
indexing.

The Kaggle sample is licensed **CC BY-NC-SA 4.0**. The generated PDF includes
dataset attribution and license information. Review the upstream
[Anime Persona QA dataset card](https://huggingface.co/datasets/IkSin/anime-persona-qa)
and its source dataset's terms before redistribution or commercial use.

### Run the evaluation

```bash
python main.py
```

The first run downloads the Kaggle catalog and Hugging Face test split, creates
the PDF, and embeds missing records into the persistent local Chroma database.
Later runs reuse the Chroma index and only add changed or missing chunks.

### Chat with the catalog

```bash
python -m rag_pipeline.chat
```

Ask about titles, synopses, genres, studios, years, or request recommendations.
The assistant is instructed to use the retrieved catalog only, cite factual
claims with record IDs, and state when the source material is insufficient.
Type `exit` or `quit` to end the session.

## 📊 Evaluation

The evaluator uses the held-out `test` split of
[IkSin/anime-persona-qa](https://huggingface.co/datasets/IkSin/anime-persona-qa),
not questions synthesized from the Kaggle corpus. Each benchmark example
contains a character-focused question, an expected character, anime title, and
reference description.

| Metric | Range | Meaning |
| --- | --- | --- |
| `retrieval_title_hit_at_k` | 0 or 1 | Whether the expected anime title appears among the top-k retrieved catalog titles |
| `groundedness` | 0 to 1 | LLM-judge estimate of whether answer claims are supported by retrieved catalog context |
| `citation_validity` | 0 or 1 | Whether the answer includes citations and every cited ID belongs to the retrieved records |

Groundedness is judged by `RAG_JUDGE_MODEL`. Treat judge scores as a monitoring
signal, not as human-verified truth. The per-example CSV includes the question,
reference, answer, retrieved titles/source IDs, citations, scores, and judge
reason.

Generated artifacts:

| Path | Contents |
| --- | --- |
| `artifacts/anime_catalog_sample.pdf` | Attributed PDF export of the indexed Kaggle sample |
| `artifacts/chroma_db/` | Persistent local Chroma database |
| `artifacts/anime_rag_evaluation.csv` | Per-question evaluation details |
| `artifacts/anime_rag_evaluation.png` | Mean score chart |
| `artifacts/rag_results.json` | Raw RAG outputs and retrieved context |

The `artifacts/` directory is excluded from Git.

## 🔭 Langfuse observability

When all Langfuse keys are configured, the pipeline:

1. Initializes the client using `from langfuse import get_client; langfuse = get_client()`.
2. Fetches the `anime-rag-answer` chat prompt using `LANGFUSE_PROMPT_LABEL`; if that prompt label is missing, it creates the initial version with that label.
3. Creates a trace for every chat turn, with nested `retrieve-anime-context` retriever and `generate-anime-answer` generation observations.
4. Records retrieved source IDs, retrieved context, answer, prompt name/version, model, and available token usage.
5. Traces each `judge-answer-groundedness` model call.
6. Creates/updates the `anime-persona-qa-test` Langfuse dataset from the independent benchmark and runs a named experiment with the three metrics above.
7. Flushes buffered observations before the CLI exits.

If Langfuse keys are absent, local chat and evaluation still run; the program
logs that remote tracing and experiments are disabled. Supplying only one key
is an error.
Set `LANGFUSE_ENABLED=false` to skip remote Langfuse connections even when
keys are present. This is useful in CI when Langfuse is running only on a
developer's machine.

## ⚙️ CircleCI

The CircleCI job installs the project from `pyproject.toml`, caches the Hugging
Face model directory (`~/.cache/huggingface/hub`) between builds, runs `main.py`
with a 30-minute no-output timeout, and stores the generated PDF, CSV, chart, and
raw results as build artifacts.
Configure these as CircleCI project environment variables or attach a CircleCI
context to the job:

- `ALIBABA_API_KEY`
- `KAGGLE_TOKEN`
- `HF_TOKEN` (recommended to authenticate Hub requests and avoid anonymous rate limits)
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` only
  when enabling remote Langfuse.

CircleCI cannot read a developer's local `.env`; do not commit or upload that
file. Langfuse variables are optional for a local run but must be configured in
CircleCI to publish traces, datasets, and experiments.
The `enable_langfuse` CircleCI pipeline parameter defaults to `false`, so the
evaluation and report artifacts work without a hosted Langfuse server. Set it
to `true` only when `LANGFUSE_BASE_URL` points to a server reachable from
CircleCI and the Langfuse API keys are configured.
Set `LANGFUSE_BASE_URL` to the URL that the CircleCI runner can reach. Do not
copy a local `http://localhost:3000` self-hosted URL into CircleCI: `localhost`
there refers to the CircleCI container, not your machine. Use your Langfuse
Cloud region URL or an externally/network-accessible self-hosted URL.

Pipeline parameters can override the chat, embedding, and judge model names,
document count, and held-out query count. See
[.circleci/config.yml](.circleci/config.yml).

## 🧰 Development

Install the package in editable mode and run the focused tests:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

Please include focused regression tests with pull requests and avoid committing
credentials, downloaded datasets, generated reports, or local Chroma files.

## 📄 Data and attribution

- Knowledge base: [AiMi Anime RAG and Receipts Dataset Sample](https://www.kaggle.com/datasets/divyanshusingh369/aimi-anime-rag-and-receipts-dataset-sample), by Divyanshu Singh369, **CC BY-NC-SA 4.0**.
- Evaluation benchmark: [Anime Persona QA](https://huggingface.co/datasets/IkSin/anime-persona-qa), held-out `test` split. The upstream card attributes descriptions to [AniPersonaCaps](https://huggingface.co/datasets/mrzjy/AniPersonaCaps); check that card for applicable rights and restrictions.

Data is downloaded at runtime and is not vendored in this repository.
