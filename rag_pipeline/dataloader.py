import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.data_source import (
    ANIME_ID_COLUMN,
    ANIME_JAPANESE_TITLE_COLUMN,
    ANIME_POPULARITY_COLUMN,
    ANIME_TITLE_COLUMN,
    CHARACTER_ANIME_WORK_COLUMNS,
    CHARACTER_ID_COLUMN,
    CHARACTER_PROFILE_COLUMNS,
    DETAILS_CORE_COLUMNS,
    DATASET_HANDLE,
    WORK_ANIME_ID_COLUMN,
    download_dataset,
    read_dataset_csv,
)
from rag_pipeline.reporting import write_anime_catalog_csv, write_anime_catalog_pdf

logger = logging.getLogger(__name__)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(filter(None, (_as_text(part) for part in value)))
    if isinstance(value, dict):
        return ", ".join(f"{key}: {_as_text(item)}" for key, item in value.items())
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _record_id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _title(details: dict[str, Any]) -> str:
    return (
        _as_text(details.get(ANIME_TITLE_COLUMN))
        or _as_text(details.get(ANIME_JAPANESE_TITLE_COLUMN))
        or "Untitled anime"
    )


def _record_text(record: dict[str, Any]) -> str:
    lines = []
    for section_name in ("details", "character_anime_works", "characters"):
        lines.append(f"\n{section_name.replace('_', ' ').title()}:")
        section = record[section_name]
        section_rows = section if isinstance(section, list) else [section]
        for section_index, section_row in enumerate(section_rows, start=1):
            if isinstance(section, list):
                lines.append(f"Record {section_index}:")
            for field, raw_value in section_row.items():
                value = _as_text(raw_value)
                if value:
                    lines.append(f"{field}: {value}")
    return "\n".join(lines)


class AnimeDataLoader:
    """Downloads and combines the Kaggle anime CSVs into anime-level records."""

    def __init__(
        self,
        dataset_handle: str = DATASET_HANDLE,
        sample_size: int | None = None,
        pdf_path: str | Path = "artifacts/anime_catalog.pdf",
        csv_path: str | Path = "artifacts/anime_catalog.csv",
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
    ) -> None:
        self.dataset_handle = dataset_handle
        self.sample_size = sample_size
        self.pdf_path = Path(pdf_path)
        self.csv_path = Path(csv_path)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    @staticmethod
    def _require_columns(frame: pd.DataFrame, filename: str, required: set[str]) -> None:
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required columns: {', '.join(sorted(missing))}"
            )

    def _load_rows(self) -> list[dict[str, Any]]:
        if self.sample_size is not None and self.sample_size < 1:
            raise ValueError("sample_size must be greater than zero")

        dataset_directory = download_dataset(self.dataset_handle)
        details = read_dataset_csv(dataset_directory, "details.csv")
        works = read_dataset_csv(dataset_directory, "character_anime_works.csv")
        characters = read_dataset_csv(dataset_directory, "characters.csv")
        self._require_columns(
            details,
            "details.csv",
            set(DETAILS_CORE_COLUMNS),
        )
        self._require_columns(
            works,
            "character_anime_works.csv",
            set(CHARACTER_ANIME_WORK_COLUMNS),
        )
        self._require_columns(
            characters,
            "characters.csv",
            set(CHARACTER_PROFILE_COLUMNS),
        )
        if details.empty:
            raise ValueError(f"The Kaggle dataset contains no anime rows: {dataset_directory}")

        details = details.dropna(subset=[ANIME_ID_COLUMN]).drop_duplicates(
            subset=[ANIME_ID_COLUMN], keep="first"
        )
        if ANIME_POPULARITY_COLUMN in details.columns:
            details[ANIME_POPULARITY_COLUMN] = pd.to_numeric(
                details[ANIME_POPULARITY_COLUMN], errors="coerce"
            )
            details = details.sort_values(
                ANIME_POPULARITY_COLUMN,
                ascending=True,
                na_position="last",
                kind="stable",
            )
        if self.sample_size is not None:
            details = details.head(self.sample_size)
        anime_ids = {_record_id(value) for value in details[ANIME_ID_COLUMN]}
        works = works[
            works[WORK_ANIME_ID_COLUMN].map(_record_id).isin(anime_ids)
        ].drop_duplicates(subset=list(CHARACTER_ANIME_WORK_COLUMNS), keep="first")
        characters = characters.dropna(subset=[CHARACTER_ID_COLUMN]).drop_duplicates()
        characters = characters.groupby(CHARACTER_ID_COLUMN, sort=False, as_index=False).first()

        characters_by_id = {
            _record_id(row[CHARACTER_ID_COLUMN]): {
                column: _json_value(value) for column, value in row.items()
            }
            for row in characters.to_dict(orient="records")
        }
        works_by_anime: dict[str, list[dict[str, Any]]] = {}
        character_ids_by_anime: dict[str, set[str]] = {}
        for row in works.to_dict(orient="records"):
            anime_id = _record_id(row[WORK_ANIME_ID_COLUMN])
            character_id = _record_id(row[CHARACTER_ID_COLUMN])
            works_by_anime.setdefault(anime_id, []).append(
                {column: _json_value(value) for column, value in row.items()}
            )
            character_ids_by_anime.setdefault(anime_id, set()).add(character_id)

        records = []
        for row in details.to_dict(orient="records"):
            anime_id = _record_id(row[ANIME_ID_COLUMN])
            records.append(
                {
                    "mal_id": anime_id,
                    "details": {column: _json_value(value) for column, value in row.items()},
                    "character_anime_works": works_by_anime.get(anime_id, []),
                    "characters": [
                        characters_by_id[character_id]
                        for character_id in sorted(character_ids_by_anime.get(anime_id, set()))
                        if character_id in characters_by_id
                    ],
                }
            )
        return records

    def load_data(self) -> list[Document]:
        rows = self._load_rows()
        documents: list[Document] = []
        for index, row in enumerate(rows, start=1):
            source_id = f"ANIME-{row['mal_id']}"
            title = _title(row["details"])
            document = Document(
                page_content=_record_text(row),
                metadata={
                    "source_id": source_id,
                    "anime_id": row["mal_id"],
                    "title": title,
                    "title_japanese": _as_text(
                        row["details"].get(ANIME_JAPANESE_TITLE_COLUMN)
                    ),
                    "row_index": index,
                    "source": self.dataset_handle,
                },
            )
            for chunk_index, chunk in enumerate(self.text_splitter.split_documents([document])):
                chunk.page_content = (
                    f"Source ID: {source_id}\nAnime title: {title}\n\n{chunk.page_content}"
                )
                chunk.metadata["chunk_index"] = chunk_index
                documents.append(chunk)

        write_anime_catalog_csv(rows, self.csv_path)
        write_anime_catalog_pdf(
            rows,
            self.pdf_path,
            dataset_handle=self.dataset_handle,
        )
        logger.info(
            "Loaded %s anime records into %s searchable chunks; CSV and PDF written to %s and %s",
            len(rows),
            len(documents),
            self.csv_path,
            self.pdf_path,
        )
        return documents


DollyDataLoader = AnimeDataLoader
