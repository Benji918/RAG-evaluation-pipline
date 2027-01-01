import json
import logging
import math
import re
import unicodedata
from typing import Any

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)
METRIC_COLUMNS = [
    "retrieval_title_hit_at_k",
    "ground_truth_match",
    "groundedness",
    "citation_validity",
]
# 5 RAG answers (chat) + 5 groundedness judgments = 10 LLM calls per run.
MAX_EVALUATION_RESULTS = 5
# Langfuse's dataset_items.list endpoint rejects limit > 100; the SDK paginates automatically.
LANGFUSE_DATASET_PAGE_SIZE = 100


def _normalized_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _ground_truth_match(
    answer: str,
    expected_answers: list[str],
    evaluation_type: str,
) -> float:
    usable_answers = [
        str(answer).strip()
        for answer in expected_answers
        if str(answer).strip()
    ]
    if not usable_answers:
        return 0.0

    normalized_answer = _normalized_title(answer)
    normalized_expected = [
        _normalized_title(expected)
        for expected in usable_answers
        if _normalized_title(expected)
    ]
    if not normalized_expected:
        return 0.0

    matched = sum(
        1
        for expected in normalized_expected
        if expected in normalized_answer
    )
    if evaluation_type == "recommendation":
        return float(matched / len(normalized_expected))
    return float(matched == len(normalized_expected))


class RAGEvaluator:
    """Scores catalog retrieval, answer grounding, and citation validity."""

    def __init__(
        self,
        evaluator_llm: BaseChatModel,
        langfuse_client: Any | None = None,
    ) -> None:
        self.evaluator_llm = evaluator_llm
        self.langfuse = langfuse_client

    def _score_groundedness(self, result: dict[str, Any]) -> tuple[float, str]:
        messages = [
            {
                "role": "system",
                "content": (
                    "Judge whether the answer's factual claims are supported by the supplied "
                    "anime catalog sources. Ignore style. Return only JSON with a numeric "
                    '"score" from 0 to 1 and a short "reason". Give 1 only when claims are '
                    "supported; give 0 for unsupported or contradicted claims. A clear statement "
                    "that evidence is unavailable may score 1."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{result['question']}\n\nAnswer:\n{result['answer']}\n\n"
                    f"Retrieved catalog sources:\n{chr(10).join(result['contexts'])}"
                ),
            },
        ]
        if self.langfuse is None:
            response = self.evaluator_llm.invoke(messages)
        else:
            with self.langfuse.start_as_current_observation(
                as_type="generation",
                name="judge-answer-groundedness",
                model=getattr(self.evaluator_llm, "model_name", None),
                input=messages,
            ) as generation:
                response = self.evaluator_llm.invoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                generation.update(
                    output=response.content,
                    usage_details={
                        "input": usage.get("input_tokens", 0),
                        "output": usage.get("output_tokens", 0),
                    },
                )

        content = response.content if isinstance(response.content, str) else str(response.content)
        verdict = json.loads(content)
        score = float(verdict["score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Groundedness score must be in [0, 1], got {score}")
        return score, str(verdict["reason"])

    def evaluate_results(self, rag_results: list[dict[str, Any]]) -> pd.DataFrame:
        if not rag_results:
            raise ValueError("Cannot evaluate an empty result set")

        selected_results = rag_results[:MAX_EVALUATION_RESULTS]
        if len(rag_results) > MAX_EVALUATION_RESULTS:
            logger.info(
                "Limiting evaluation to %s of %s results to cap judge LLM calls",
                MAX_EVALUATION_RESULTS,
                len(rag_results),
            )

        rows = []
        for result in selected_results:
            retrieved_ids = set(result["retrieved_source_ids"])
            retrieved_titles = {
                _normalized_title(title) for title in result["retrieved_titles"]
            }
            citations = result["citations"]
            expected_answers = [
                str(answer)
                for answer in result.get("expected_answers", [])
                if str(answer).strip()
            ]
            if not expected_answers and result.get("ground_truth"):
                expected_answers = [str(result["ground_truth"])]
            expected_source_ids = result.get("expected_source_ids", [])
            groundedness, reason = self._score_groundedness(result)
            rows.append(
                {
                    "case_id": result["case_id"],
                    "question": result["question"],
                    "answer": result["answer"],
                    "expected_title": result["expected_title"],
                    "expected_character": result["expected_character"],
                    "expected_answers": expected_answers,
                    "expected_source_ids": expected_source_ids,
                    "evaluation_type": result.get("evaluation_type", ""),
                    "retrieved_titles": result["retrieved_titles"],
                    "retrieved_source_ids": result["retrieved_source_ids"],
                    "retrieved_source_references": result.get(
                        "retrieved_source_references",
                        [
                            source_id
                            for source_id in result["retrieved_source_ids"]
                        ],
                    ),
                    "expected_source_references": [
                        (
                            f"{source_id} ({result['expected_title']})"
                            if result["expected_title"]
                            else source_id
                        )
                        for source_id in expected_source_ids
                    ],
                    "citations": citations,
                    "contexts": result["contexts"],
                    "ground_truth": result["ground_truth"],
                    "retrieval_title_hit_at_k": float(
                        _normalized_title(result["expected_title"]) in retrieved_titles
                    ),
                    "ground_truth_match": _ground_truth_match(
                        result["answer"],
                        expected_answers,
                        result.get("evaluation_type", ""),
                    ),
                    "groundedness": groundedness,
                    "groundedness_reason": reason,
                    "citation_validity": float(
                        bool(citations)
                        and all(citation in retrieved_ids for citation in citations)
                        and (
                            not expected_source_ids
                            or any(
                                citation in expected_source_ids
                                for citation in citations
                            )
                        )
                    ),
                }
            )

        results = pd.DataFrame(rows)
        logger.info("Mean evaluation scores: %s", results[METRIC_COLUMNS].mean().round(3).to_dict())
        return results

    def run_langfuse_experiment(
        self,
        evaluation_rows: pd.DataFrame,
        rag_results: list[dict[str, Any]],
        rag_pipeline: Any,
    ) -> Any | None:
        if self.langfuse is None:
            logger.warning("Langfuse is not configured; skipping remote dataset and experiment sync")
            return None

        from langfuse import Evaluation
        from langfuse.api.commons.errors.not_found_error import NotFoundError

        dataset_name = "anime-csv-grounded-evaluation"
        try:
            dataset = self.langfuse.get_dataset(dataset_name, fetch_items_page_size=LANGFUSE_DATASET_PAGE_SIZE)
        except NotFoundError:
            self.langfuse.create_dataset(
                name=dataset_name,
                description=(
                    "CSV-grounded character, nickname, and recommendation cases sourced "
                    "from the Kaggle anime dataset."
                ),
                metadata={
                    "source": "neelagiriaditya/anime-dataset-jan-1917-to-oct-2025",
                    "files": [
                        "character_anime_works.csv",
                        "character_nicknames.csv",
                        "characters.csv",
                        "recommendations.csv",
                    ],
                },
            )
            dataset = self.langfuse.get_dataset(dataset_name, fetch_items_page_size=LANGFUSE_DATASET_PAGE_SIZE)

        evaluation_case_ids = set(evaluation_rows["case_id"])
        selected_results = [
            result for result in rag_results if result["case_id"] in evaluation_case_ids
        ]
        existing_ids = {item.id for item in dataset.items}
        results_by_case = {item["case_id"]: item for item in selected_results}
        scores_by_source = {
            row["case_id"]: row
            for row in evaluation_rows.to_dict(orient="records")
        }
        for result in selected_results:
            item_id = result["case_id"]
            if item_id not in existing_ids:
                self.langfuse.create_dataset_item(
                    dataset_name=dataset_name,
                    id=item_id,
                    input={
                        "question": result["question"],
                        "case_id": item_id,
                        "evaluation_type": result["evaluation_type"],
                        "expected_title": result["expected_title"],
                        "expected_source_ids": result["expected_source_ids"],
                        "expected_source_references": (
                            [
                                (
                                    f"{source_id} ({result['expected_title']})"
                                    if result["expected_title"]
                                    else source_id
                                )
                                for source_id in result["expected_source_ids"]
                            ]
                        ),
                    },
                    expected_output={
                        "anime": result["expected_title"],
                        "character": result["expected_character"],
                        "description": result["ground_truth"],
                        "answers": result["expected_answers"],
                        "source_ids": result["expected_source_ids"],
                    },
                    metadata={
                        "source": "neelagiriaditya/anime-dataset-jan-1917-to-oct-2025"
                    },
                )

        dataset = self.langfuse.get_dataset(dataset_name, fetch_items_page_size=LANGFUSE_DATASET_PAGE_SIZE)

        def task(*, item: Any, **_: Any) -> dict[str, Any]:
            item_input = item.input
            case_id = item_input["case_id"]
            if case_id in results_by_case:
                return results_by_case[case_id]
            # Avoid extra LLM calls for stale dataset items outside this run's evaluation sample.
            return {
                "answer": "",
                "contexts": [],
                "retrieved_titles": [],
                "retrieved_source_ids": [],
                "retrieved_source_references": [],
                "citations": [],
                "expected_answers": item.expected_output.get("answers", []),
                "evaluation_type": item.input.get("evaluation_type", ""),
            }

        def metric(name: str):
            def score(*, input: dict[str, Any], output: dict[str, Any], **_: Any) -> Any:
                row = scores_by_source.get(input["case_id"])
                if row is not None:
                    value = float(row[name])
                    comment = row["groundedness_reason"] if name == "groundedness" else ""
                elif name == "groundedness":
                    value, comment = 0.0, "Not evaluated in this run"
                elif name == "retrieval_title_hit_at_k":
                    retrieved_titles = {
                        _normalized_title(title) for title in output["retrieved_titles"]
                    }
                    value = float(_normalized_title(input["expected_title"]) in retrieved_titles)
                    comment = "Expected anime title present in top-k retrieved records"
                elif name == "ground_truth_match":
                    expected_answers = output.get("expected_answers", [])
                    value = _ground_truth_match(
                        output.get("answer", ""),
                        expected_answers,
                        input.get("evaluation_type", ""),
                    )
                    if input.get("evaluation_type") == "recommendation":
                        comment = "Fraction of CSV-grounded recommendations named in the RAG answer"
                    else:
                        comment = "Every CSV-grounded expected answer appears in the RAG answer"
                else:
                    citations = output["citations"]
                    expected_source_ids = input.get("expected_source_ids", [])
                    value = float(
                        bool(citations)
                        and all(citation in output["retrieved_source_ids"] for citation in citations)
                        and (
                            not expected_source_ids
                            or any(citation in expected_source_ids for citation in citations)
                        )
                    )
                    comment = "Citations resolve to retrieved sources and include expected evidence"
                return Evaluation(name=name, value=value, comment=comment)

            return score

        experiment = dataset.run_experiment(
            name="anime-rag-evaluation",
            description="Anime RAG evaluation on catalog-derived questions.",
            task=task,
            evaluators=[metric(name) for name in METRIC_COLUMNS],
            metadata={
                "benchmark": "neelagiriaditya/anime-dataset-jan-1917-to-oct-2025",
                "knowledge_base": "neelagiriaditya/anime-dataset-jan-1917-to-oct-2025",
            },
        )
        logger.info("Langfuse experiment completed: %s", experiment.format())
        return experiment


RAGASEvaluator = RAGEvaluator