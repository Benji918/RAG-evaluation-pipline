# 🎌 Anime RAG Evaluation Pipeline

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/)
[![CircleCI](https://circleci.com/gh/Benji918/RAG-evaluation-pipline.svg?style=svg)](https://circleci.com/gh/Benji918/RAG-evaluation-pipline)

An anime question-answering and recommendation assistant powered by a persistent
LangChain-Chroma vector store, Alibaba OpenAI-compatible models, and Langfuse
tracing and experiments.

The project deliberately separates its **knowledge base** from its **evaluation
benchmark**:

| Purpose | Dataset files | Usage |
| --- | --- | --- |
| RAG knowledge base | [Anime Dataset Jan 1917 to Oct 2025](https://www.kaggle.com/datasets/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025): `details.csv`, `character_anime_works.csv`, and `characters.csv` | Joined by MyAnimeList anime and character IDs into one catalog record per anime; indexed in Chroma and exported as one CSV and PDF |
| Evaluation ground truth | The same dataset's `character_anime_works.csv`, `character_nicknames.csv`, `characters.csv`, and `recommendations.csv` | Generates character, nickname, and recommendation questions with expected answers and source IDs; nickname and recommendation rows remain evaluation-only |

## ✨ Features

- 🔎 Semantic retrieval over anime titles, synopses, tags, staff, and ratings.
- 💬 Interactive question answering and catalog-grounded recommendations.
- 📚 A generated combined CSV and `anime_catalog_sample.pdf`, grouped by anime ID and attributed to the Kaggle source.
- 🔗 Answers cite retrieved catalog records, for example `[ANIME-2928]`.
- 🧪 CSV-grounded character, nickname, and recommendation questions.
- 📏 Retrieval title hit@k, answer groundedness, and citation-validity metrics.
- 📊 Per-question CSV results and a summary chart.
- 🧠 Alibaba chat and judge models with local `sentence-transformers/all-MiniLM-L6-v2` embeddings via Sentence Transformers.
- 📈 Nested Langfuse traces for retrieval, answer generation, and groundedness judging.
- 🗂️ Versioned Langfuse prompts, dataset items, experiments, and scores.
- ⚙️ CircleCI evaluation with generated reports stored as build artifacts.

## 🏗️ Pipeline

```text
Kaggle anime CSV files
        │
        ├── join on mal_id / character_mal_id
        ├── combined CSV + grouped PDF: artifacts/anime_catalog_sample.*
        └── anime records → chunks → embeddings → persistent Chroma
                                                  │
CSV-derived question + expected answer/source ID ─┤
                                                  └── retrieved sources → cited answer
                                                                          ├── exact ground-truth match
                                                                          ├── citation validation + groundedness judge
                                                                          └── CSV, chart, Langfuse experiment
```

Anime details, character-to-anime work links, and character profiles are joined
into one record per anime ID; repeated relationship and character rows are
deduplicated. The merged CSV exposes anime details as columns and stores the
one-to-many character work and profile records as JSON arrays; the PDF renders
those sections together under each anime ID. Nicknames
and recommendations provide evaluation answers but are not indexed, so those
cases can reveal facts the knowledge base cannot currently support without
leaking evaluation-only data into retrieval.
The source `title` column is treated as the primary/English display title;
`title_japanese` is retained separately as the original Japanese title. Every
retrieval chunk repeats the primary title and its `ANIME-<mal_id>` citation ID.

The joins and evaluation fields follow the source CSV schema:

| CSV | Columns used |
| --- | --- |
| `details.csv` | `mal_id` (anime key), `title` (primary title), and `title_japanese`; all 29 columns are retained in the catalog |
| `character_anime_works.csv` | `anime_mal_id` joins to `details.mal_id`; `character_mal_id` joins to character records; `character_name` and `role` are retained |
| `characters.csv` | `character_mal_id` joins to works; all seven profile columns are retained |
| `character_nicknames.csv` | `character_mal_id` joins to character profiles; `nickname` supplies nickname ground truth |
| `recommendations.csv` | `mal_id` and `recommendation_mal_id` both join to `details.mal_id` for source and recommended titles |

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
| `HF_TOKEN` | Recommended | Hugging Face Hub token for authenticating the embedding model download and reducing anonymous Hub rate limits |
| `LANGFUSE_ENABLED` | No | Set to `false` to disable Langfuse; defaults to enabled when keys are configured |
| `LANGFUSE_PUBLIC_KEY` | For Langfuse | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | For Langfuse | Langfuse project secret key |
| `LANGFUSE_BASE_URL` | For Langfuse | Langfuse host, for example `https://cloud.langfuse.com` |
| `LANGFUSE_PROMPT_LABEL` | No | Prompt deployment label; defaults to `production` |
| `DOCUMENTS_SAMPLE_SIZE` | No | Number of catalog rows to index, selected by popularity rank; defaults to `500` |
| `QUERY_SAMPLE_SIZE` | No | Number of CSV-grounded evaluation questions; defaults to `5` (5 chat + up to 5 judge LLM calls) |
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

The generated PDF attributes the Kaggle dataset. Review its Kaggle dataset page
for current attribution and usage terms before redistribution or commercial
use.

### Run the evaluation

```bash
python main.py
```

The first run downloads the Kaggle dataset, creates the combined CSV and PDF,
and embeds catalog records into the persistent local Chroma database. It also
builds the evaluation questions and expected answers from the dataset's CSVs.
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

Evaluation cases are generated from the downloaded Kaggle CSVs and restricted
to anime IDs present in the indexed catalog sample. Cases cover character work
links and names, character nicknames, and anime recommendations. Each case
stores its exact expected answer(s), anime source ID(s), and question type.

| Metric | Range | Meaning |
| --- | --- | --- |
| `retrieval_title_hit_at_k` | 0 or 1 | Whether the expected anime title appears among the top-k retrieved catalog titles |
| `ground_truth_match` | 0 to 1 | 1 when an exact character/name/nickname answer contains every expected value; recommendation answers receive fraction coverage for the expected recommended titles |
| `groundedness` | 0 to 1 | LLM-judge estimate of whether answer claims are supported by retrieved catalog context |
| `citation_validity` | 0 or 1 | Whether citations resolve to retrieved records and include an expected anime source ID |

Groundedness is judged by `RAG_JUDGE_MODEL`. Treat judge scores as a monitoring
signal, not as human-verified truth. `ground_truth_match` and
`citation_validity` are deterministic checks against source CSV values.
Nickname and recommendation cases are deliberately not added to the knowledge
base, so failures there identify missing corpus coverage.

Generated artifacts:

| Path | Contents |
| --- | --- |
| `artifacts/anime_catalog.csv` | One row per anime ID with an explicit title/details section and nested character-work and character sections |
| `artifacts/anime_catalog_sample.pdf` | PDF catalog with all three source sections grouped under each anime ID |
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
6. Creates/updates the `anime-csv-grounded-evaluation` Langfuse dataset from the CSV-derived cases and runs a named experiment with the four metrics above.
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
- `HF_TOKEN` (recommended to authenticate embedding-model Hub requests and avoid anonymous rate limits)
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

- Knowledge base and evaluation source: [Anime Dataset Jan 1917 to Oct 2025](https://www.kaggle.com/datasets/neelagiriaditya/anime-dataset-jan-1917-to-oct-2025). Review the dataset page for attribution and usage terms.

Data is downloaded at runtime and is not vendored in this repository.
