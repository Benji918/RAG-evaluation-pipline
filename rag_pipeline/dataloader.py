import logging
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from kagglehub import dataset_download
from kagglehub.config import set_kaggle_api_token
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.reporting import write_anime_catalog_pdf

logger = logging.getLogger(__name__)

DATASET_HANDLE = "divyanshusingh369/aimi-anime-rag-and-receipts-dataset-sample"
DATASET_LICENSE = "CC BY-NC-SA 4.0"
CONTENT_FIELDS = (
    "Main Title", "Official Title (en)", "Official Title (ja)", "Synopsis",
    "Type", "Season", "Year", "filter_type", "filter_year", "Tags",
    "Char Tags", "Max Rating", "Animation Work", "Direction",
    "Original Work", "Music", "Cast",
)


def _as_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(filter(None, (_as_text(part) for part in value)))
    if isinstance(value, dict):
        return ", ".join(f"{key}: {_as_text(item)}" for key, item in value.items())
    return str(value).strip()


def _title(row: dict[str, Any]) -> str:
    return _as_text(row.get("Official Title (en)")) or _as_text(row.get("Main Title")) or "Untitled anime"


def _record_text(row: dict[str, Any], source_id: str) -> str:
    lines = [f"Source ID: {source_id}", f"Anime title: {_title(row)}"]
    for field in CONTENT_FIELDS:
        value = _as_text(row.get(field))
        if value:
            lines.append(f"{field}: {value}")
    return "\n".join(lines)


class AnimeDataLoader:
    """Downloads the Kaggle anime sample and prepares catalog documents and eval queries."""

    def __init__(
        self,
        dataset_handle: str = DATASET_HANDLE,
        sample_size: int | None = None,
        pdf_path: str | Path = "artifacts/anime_catalog_sample.pdf",
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
    ) -> None:
        self.dataset_handle = dataset_handle
        self.sample_size = sample_size
        self.query_sample_size = query_sample_size
        self.pdf_path = Path(pdf_path)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def _load_frame(self) -> pd.DataFrame:
        load_dotenv()
        kaggle_token = os.getenv("KAGGLE_TOKEN")
        if kaggle_token:
            set_kaggle_api_token(kaggle_token)

        dataset_directory = Path(dataset_download(self.dataset_handle))
        parquet_files = sorted(dataset_directory.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(
                f"No Parquet catalog was found in the downloaded Kaggle dataset: {dataset_directory}"
            )
        frame = pd.read_parquet(parquet_files[0])
        if frame.empty:
            raise ValueError(f"The Kaggle dataset contains no anime rows: {parquet_files[0]}")
        if self.sample_size is not None:
            if self.sample_size < 1:
                raise ValueError("sample_size must be greater than zero")
            frame = frame.head(self.sample_size)
        return frame.reset_index(drop=True)

    def load_data(self) -> list[Document]:
        rows = self._load_frame().to_dict(orient="records")
        documents: list[Document] = []
        for index, row in enumerate(rows, start=1):
            source_id = f"ANIME-{index:05d}"
            document = Document(
                page_content=_record_text(row, source_id),
                metadata={
                    "source_id": source_id,
                    "title": _title(row),
                    "main_title": _as_text(row.get("Main Title")),
                    "row_index": index,
                    "source": self.dataset_handle,
                },
            )
            for chunk_index, chunk in enumerate(self.text_splitter.split_documents([document])):
                chunk.metadata["chunk_index"] = chunk_index
                documents.append(chunk)

        write_anime_catalog_pdf(
            rows,
            self.pdf_path,
            dataset_handle=self.dataset_handle,
            license_name=DATASET_LICENSE,
        )
        logger.info(
            "Loaded %s anime records into %s searchable chunks; PDF written to %s",
            len(rows),
            len(documents),
            self.pdf_path,
        )
        return documents


DollyDataLoader = AnimeDataLoader
