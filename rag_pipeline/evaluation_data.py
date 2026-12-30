import logging
import os
from typing import Any

from datasets import load_dataset
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BENCHMARK_DATASET = "IkSin/anime-persona-qa"
BENCHMARK_SPLIT = "test"


class AnimeBenchmarkLoader:
    """Loads a held-out anime QA benchmark, separate from the RAG catalog."""

    def __init__(
        self,
        dataset_name: str = BENCHMARK_DATASET,
        split: str = BENCHMARK_SPLIT,
        sample_size: int = 30,
        seed: int = 42,
    ) -> None:
        if sample_size < 1:
            raise ValueError("Benchmark sample_size must be greater than zero")
        self.dataset_name = dataset_name
        self.split = split
        self.sample_size = sample_size
        self.seed = seed

    def load_data(self) -> list[dict[str, Any]]:
        load_dotenv(".env")
        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
            token=os.getenv("HF_TOKEN"),
        )
        required_fields = {"question", "description", "name", "anime"}
        missing_fields = required_fields.difference(dataset.column_names)
        if missing_fields:
            raise ValueError(
                f"Benchmark {self.dataset_name} is missing required fields: "
                f"{', '.join(sorted(missing_fields))}"
            )

        sample = dataset.shuffle(seed=self.seed).select(
            range(min(self.sample_size, len(dataset)))
        )
        items = []
        for index, row in enumerate(sample, start=1):
            question = str(row["question"]).strip()
            description = str(row["description"]).strip()
            title = str(row["anime"]).strip()
            character = str(row["name"]).strip()
            if not question or not description or not title or not character:
                continue
            items.append(
                {
                    "case_id": f"anime-persona-test-{index:05d}",
                    "question": question,
                    "expected_title": title,
                    "expected_character": character,
                    "ground_truth": description,
                }
            )
        if not items:
            raise ValueError(
                f"No usable test examples found in {self.dataset_name}/{self.split}"
            )
        logger.info(
            "Loaded %s independent benchmark questions from %s/%s",
            len(items),
            self.dataset_name,
            self.split,
        )
        return items
