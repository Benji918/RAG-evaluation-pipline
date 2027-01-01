import logging
import random
from typing import Any

import pandas as pd

from rag_pipeline.data_source import (
    ANIME_ID_COLUMN,
    ANIME_TITLE_COLUMN,
    CHARACTER_ANIME_WORK_COLUMNS,
    CHARACTER_ID_COLUMN,
    CHARACTER_NAME_COLUMN,
    CHARACTER_NICKNAME_COLUMNS,
    CHARACTER_NICKNAME_COLUMN,
    CHARACTER_PROFILE_NAME_COLUMN,
    DATASET_HANDLE,
    RECOMMENDATION_ANIME_ID_COLUMN,
    RECOMMENDATION_COLUMNS,
    WORK_ANIME_ID_COLUMN,
    download_dataset,
    read_dataset_csv,
)

logger = logging.getLogger(__name__)


def _id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _make_case(
    *,
    case_id: str,
    category: str,
    question: str,
    expected_answers: list[str],
    expected_title: str,
    expected_character: str,
    source_anime_id: str,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "evaluation_type": category,
        "question": question,
        "expected_title": expected_title,
        "expected_character": expected_character,
        "expected_answers": expected_answers,
        "expected_source_ids": [f"ANIME-{source_anime_id}"],
        "ground_truth": "; ".join(expected_answers),
    }


class AnimeBenchmarkLoader:
    """Builds grounded evaluation cases from the Kaggle anime CSV files."""

    def __init__(
        self,
        dataset_handle: str = DATASET_HANDLE,
        sample_size: int = 5,
        seed: int = 42,
        anime_ids: set[str] | None = None,
    ) -> None:
        if sample_size < 1:
            raise ValueError("Benchmark sample_size must be greater than zero")
        self.dataset_handle = dataset_handle
        self.sample_size = sample_size
        self.seed = seed
        self.anime_ids = {_id(value) for value in anime_ids} if anime_ids is not None else None

    def _eligible(self, anime_id: str) -> bool:
        return self.anime_ids is None or anime_id in self.anime_ids

    def load_data(self) -> list[dict[str, Any]]:
        dataset_directory = download_dataset(self.dataset_handle)
        details = read_dataset_csv(
            dataset_directory,
            "details.csv",
            usecols=[ANIME_ID_COLUMN, ANIME_TITLE_COLUMN],
        )
        works = read_dataset_csv(
            dataset_directory,
            "character_anime_works.csv",
            usecols=list(CHARACTER_ANIME_WORK_COLUMNS),
        )
        nicknames = read_dataset_csv(
            dataset_directory,
            "character_nicknames.csv",
            usecols=list(CHARACTER_NICKNAME_COLUMNS),
        )
        characters = read_dataset_csv(
            dataset_directory,
            "characters.csv",
            usecols=[CHARACTER_ID_COLUMN, CHARACTER_PROFILE_NAME_COLUMN],
        )
        recommendations = read_dataset_csv(
            dataset_directory,
            "recommendations.csv",
            usecols=list(RECOMMENDATION_COLUMNS),
        )

        title_by_id = {
            _id(row[ANIME_ID_COLUMN]): _text(row[ANIME_TITLE_COLUMN])
            for row in details.to_dict(orient="records")
            if _id(row[ANIME_ID_COLUMN]) and _text(row[ANIME_TITLE_COLUMN])
        }
        name_by_character = {
            _id(row[CHARACTER_ID_COLUMN]): _text(row[CHARACTER_PROFILE_NAME_COLUMN])
            for row in characters.dropna(subset=[CHARACTER_ID_COLUMN])
            .drop_duplicates(CHARACTER_ID_COLUMN)
            .to_dict(orient="records")
            if _id(row[CHARACTER_ID_COLUMN])
            and _text(row[CHARACTER_PROFILE_NAME_COLUMN])
        }
        anime_by_character: dict[str, list[str]] = {}
        works_by_anime: dict[str, dict[str, str]] = {}
        for row in works.to_dict(orient="records"):
            anime_id = _id(row[WORK_ANIME_ID_COLUMN])
            character_id = _id(row[CHARACTER_ID_COLUMN])
            character_name = _text(row[CHARACTER_NAME_COLUMN]) or name_by_character.get(
                character_id, ""
            )
            if not anime_id or not character_id or not self._eligible(anime_id):
                continue
            if anime_id not in title_by_id:
                continue
            anime_by_character.setdefault(character_id, []).append(anime_id)
            if character_name:
                works_by_anime.setdefault(anime_id, {})[character_id] = character_name

        cases_by_category: dict[str, list[dict[str, Any]]] = {
            "character_work": [],
            "character_nickname": [],
            "character_name": [],
            "recommendation": [],
        }
        for anime_id, characters_for_anime in works_by_anime.items():
            for character_id, character_name in characters_for_anime.items():
                cases_by_category["character_work"].append(
                    _make_case(
                        case_id=f"character-work-{anime_id}-{character_id}",
                        category="character_work",
                        question=(
                            f"What character name is associated with character ID "
                            f"{character_id} in {title_by_id[anime_id]}?"
                        ),
                        expected_answers=[character_name],
                        expected_title=title_by_id[anime_id],
                        expected_character=character_name,
                        source_anime_id=anime_id,
                    )
                )

        nicknames_by_character: dict[str, set[str]] = {}
        for row in nicknames.to_dict(orient="records"):
            character_id = _id(row[CHARACTER_ID_COLUMN])
            nickname = _text(row[CHARACTER_NICKNAME_COLUMN])
            if character_id and nickname:
                nicknames_by_character.setdefault(character_id, set()).add(nickname)
        for character_id, aliases in nicknames_by_character.items():
            anime_ids = sorted(set(anime_by_character.get(character_id, [])))
            name = name_by_character.get(character_id, "")
            if not anime_ids or not name:
                continue
            anime_id = anime_ids[0]
            cases_by_category["character_nickname"].append(
                _make_case(
                    case_id=f"character-nickname-{character_id}",
                    category="character_nickname",
                    question=f"What nicknames are listed for {name}?",
                    expected_answers=sorted(aliases),
                    expected_title=title_by_id[anime_id],
                    expected_character=name,
                    source_anime_id=anime_id,
                )
            )

        for character_id, name in name_by_character.items():
            anime_ids = sorted(set(anime_by_character.get(character_id, [])))
            if not anime_ids:
                continue
            anime_id = anime_ids[0]
            cases_by_category["character_name"].append(
                _make_case(
                    case_id=f"character-name-{character_id}",
                    category="character_name",
                    question=f"What is the name of character ID {character_id}?",
                    expected_answers=[name],
                    expected_title=title_by_id[anime_id],
                    expected_character=name,
                    source_anime_id=anime_id,
                )
            )

        recommendations_by_anime: dict[str, set[str]] = {}
        for row in recommendations.to_dict(orient="records"):
            anime_id = _id(row[ANIME_ID_COLUMN])
            recommended_id = _id(row[RECOMMENDATION_ANIME_ID_COLUMN])
            if (
                anime_id
                and recommended_id
                and self._eligible(anime_id)
                and self._eligible(recommended_id)
                and anime_id in title_by_id
                and recommended_id in title_by_id
            ):
                recommendations_by_anime.setdefault(anime_id, set()).add(
                    title_by_id[recommended_id]
                )
        for anime_id, titles in recommendations_by_anime.items():
            cases_by_category["recommendation"].append(
                _make_case(
                    case_id=f"recommendations-{anime_id}",
                    category="recommendation",
                    question=f"Which anime titles are recommended alongside {title_by_id[anime_id]}?",
                    expected_answers=sorted(titles),
                    expected_title=title_by_id[anime_id],
                    expected_character="",
                    source_anime_id=anime_id,
                )
            )

        rng = random.Random(self.seed)
        for cases in cases_by_category.values():
            rng.shuffle(cases)
        selected = []
        category_names = list(cases_by_category)
        while len(selected) < self.sample_size and any(cases_by_category.values()):
            for category in category_names:
                if cases_by_category[category] and len(selected) < self.sample_size:
                    selected.append(cases_by_category[category].pop())
        if not selected:
            raise ValueError(
                "The Kaggle CSVs produced no evaluation cases for the selected anime IDs"
            )
        logger.info(
            "Loaded %s grounded evaluation questions from %s",
            len(selected),
            self.dataset_handle,
        )
        return selected
