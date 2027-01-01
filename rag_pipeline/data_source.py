import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from kagglehub import dataset_download
from kagglehub.config import set_kaggle_api_token


DATASET_HANDLE = "neelagiriaditya/anime-dataset-jan-1917-to-oct-2025"
ANIME_ID_COLUMN = "mal_id"
ANIME_TITLE_COLUMN = "title"
ANIME_JAPANESE_TITLE_COLUMN = "title_japanese"
ANIME_POPULARITY_COLUMN = "popularity"
WORK_ANIME_ID_COLUMN = "anime_mal_id"
CHARACTER_ID_COLUMN = "character_mal_id"
CHARACTER_NAME_COLUMN = "character_name"
CHARACTER_PROFILE_NAME_COLUMN = "name"
CHARACTER_NICKNAME_COLUMN = "nickname"
WORK_ROLE_COLUMN = "role"
RECOMMENDATION_ANIME_ID_COLUMN = "recommendation_mal_id"

DETAILS_CORE_COLUMNS = (
    ANIME_ID_COLUMN,
    ANIME_TITLE_COLUMN,
    ANIME_JAPANESE_TITLE_COLUMN,
)
CHARACTER_ANIME_WORK_COLUMNS = (
    WORK_ANIME_ID_COLUMN,
    CHARACTER_ID_COLUMN,
    CHARACTER_NAME_COLUMN,
    WORK_ROLE_COLUMN,
)
CHARACTER_PROFILE_COLUMNS = (
    CHARACTER_ID_COLUMN,
    "url",
    CHARACTER_PROFILE_NAME_COLUMN,
    "name_kanji",
    "image",
    "favorites",
    "about",
)
CHARACTER_NICKNAME_COLUMNS = (CHARACTER_ID_COLUMN, CHARACTER_NICKNAME_COLUMN)
RECOMMENDATION_COLUMNS = (ANIME_ID_COLUMN, RECOMMENDATION_ANIME_ID_COLUMN)


def download_dataset(dataset_handle: str = DATASET_HANDLE) -> Path:
    load_dotenv(".env")
    kaggle_token = os.getenv("KAGGLE_TOKEN")
    if kaggle_token:
        set_kaggle_api_token(kaggle_token)
    return Path(dataset_download(dataset_handle))


def read_dataset_csv(
    dataset_directory: str | Path,
    filename: str,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    directory = Path(dataset_directory)
    matches = sorted(directory.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} was not found in Kaggle dataset {directory}")
    if len(matches) > 1:
        raise ValueError(
            f"Expected one {filename} in Kaggle dataset {directory}; found {len(matches)}"
        )
    return pd.read_csv(matches[0], usecols=usecols)
