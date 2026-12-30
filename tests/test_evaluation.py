import unittest
from unittest.mock import patch

from datasets import Dataset
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from rag_pipeline.evaluation_data import AnimeBenchmarkLoader
from rag_pipeline.evaluator import RAGEvaluator
from rag_pipeline.pipeline import RAGPipeline


class AnimeBenchmarkLoaderTests(unittest.TestCase):
    def test_loads_independent_questions_and_preserves_case_ids(self) -> None:
        rows = Dataset.from_list(
            [
                {
                    "question": "Which anime features the blue-haired guide?",
                    "description": "A guide with a blue cloak.",
                    "anime": "Sample Anime",
                    "name": "Guide",
                    "split": "test",
                },
                {
                    "question": "Who travels with the scientist?",
                    "description": "A companion to the scientist.",
                    "anime": "Another Anime",
                    "name": "Companion",
                    "split": "test",
                },
            ]
        )
        with patch("rag_pipeline.evaluation_data.load_dataset", return_value=rows) as load:
            results = AnimeBenchmarkLoader(sample_size=2).load_data()

        load.assert_called_once_with("IkSin/anime-persona-qa", split="test")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["expected_character"], "Guide")
        self.assertEqual(results[0]["expected_title"], "Sample Anime")
        self.assertEqual(results[0]["case_id"], "anime-persona-test-00001")
        self.assertNotIn("expected_source_id", results[0])


class CitationAndEvaluationTests(unittest.TestCase):
    def test_extracts_only_formatted_catalog_citations(self) -> None:
        self.assertEqual(
            RAGPipeline._extract_citations(
                "The story follows a pilot [ANIME-00001]. [NOT-A-SOURCE] [ANIME-123456]."
            ),
            ["ANIME-00001"],
        )

    def test_scores_titles_normalized_and_rejects_missing_citations(self) -> None:
        class FakeJudge:
            def invoke(self, messages):
                return AIMessage(content='{"score": 0.75, "reason": "Mostly supported"}')

        evaluator = RAGEvaluator(FakeJudge())
        results = [
            {
                "case_id": "benchmark-1",
                "question": "Tell me about this show",
                "answer": "A supported answer [ANIME-00001]",
                "expected_title": "The Sample Anime!",
                "expected_character": "Example Character",
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001\nAnime title: The Sample Anime"],
                "ground_truth": "An independent benchmark description.",
            },
            {
                "case_id": "benchmark-2",
                "question": "Tell me about another show",
                "answer": "Unsupported answer with no citation.",
                "expected_title": "Missing Anime",
                "expected_character": "Another Character",
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": [],
                "contexts": ["Source ID: ANIME-00001\nAnime title: The Sample Anime"],
                "ground_truth": "A second independent benchmark description.",
            },
        ]

        frame = evaluator.evaluate_results(results)
        self.assertEqual(frame["retrieval_title_hit_at_k"].tolist(), [1.0, 0.0])
        self.assertEqual(frame["citation_validity"].tolist(), [1.0, 0.0])
        self.assertEqual(frame["groundedness"].tolist(), [0.75, 0.75])
        self.assertIn("case_id", frame.columns)
        self.assertNotIn("expected_source_id", frame.columns)


class ReportTests(unittest.TestCase):
    def test_writes_csv_and_chart(self) -> None:
        import tempfile
        from pathlib import Path

        import pandas as pd

        from rag_pipeline.reporting import write_evaluation_reports

        with tempfile.TemporaryDirectory() as directory:
            csv_path, chart_path = write_evaluation_reports(
                pd.DataFrame(
                    [
                        {
                            "retrieval_title_hit_at_k": 1.0,
                            "groundedness": 0.75,
                            "citation_validity": 1.0,
                        }
                    ]
                ),
                directory,
            )
            self.assertTrue(Path(csv_path).is_file())
            self.assertTrue(Path(chart_path).is_file())
            self.assertEqual(pd.read_csv(csv_path).loc[0, "groundedness"], 0.75)
