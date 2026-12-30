import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset
from langchain_core.messages import AIMessage
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from rag_pipeline.dataloader import AnimeDataLoader
from rag_pipeline.evaluation_data import AnimeBenchmarkLoader
from rag_pipeline.evaluator import RAGEvaluator
from rag_pipeline.monitoring import get_langfuse_client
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
        with (
            patch("rag_pipeline.evaluation_data.load_dotenv") as load_dotenv,
            patch("rag_pipeline.evaluation_data.load_dataset", return_value=rows) as load,
            patch.dict(os.environ, {"HF_TOKEN": "test-token"}),
        ):
            results = AnimeBenchmarkLoader(sample_size=2).load_data()

        load_dotenv.assert_called_once_with(".env")
        load.assert_called_once_with(
            "IkSin/anime-persona-qa", split="test", token="test-token"
        )
        self.assertEqual(len(results), 2)
        self.assertCountEqual(
            [result["expected_character"] for result in results], ["Guide", "Companion"]
        )
        self.assertCountEqual(
            [result["expected_title"] for result in results],
            ["Sample Anime", "Another Anime"],
        )
        self.assertEqual(
            {result["case_id"] for result in results},
            {"anime-persona-test-00001", "anime-persona-test-00002"},
        )
        self.assertTrue(all("expected_source_id" not in result for result in results))

    def test_records_are_chunked_and_exported_without_qa_benchmark_fields(self) -> None:
        import pandas as pd

        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        catalog = Path(temporary_directory.name)
        pd.DataFrame(
            [
                {
                    "Main Title": "Sample Show",
                    "Official Title (en)": "Sample Anime",
                    "Synopsis": "A catalog-only description.",
                    "Tags": "adventure, fantasy",
                    "Year": 2024,
                }
            ]
        ).to_parquet(catalog / "anime.parquet")

        with (
            patch("rag_pipeline.dataloader.load_dotenv"),
            patch(
                "rag_pipeline.dataloader.dataset_download", return_value=str(catalog)
            ),
            patch.dict(os.environ, {"KAGGLE_TOKEN": ""}),
        ):
            documents = AnimeDataLoader(pdf_path=catalog / "catalog.pdf").load_data()

        self.assertEqual(len(documents), 1)
        self.assertIn("A catalog-only description.", documents[0].page_content)
        self.assertEqual(documents[0].metadata["title"], "Sample Anime")
        self.assertNotIn("question", documents[0].metadata)
        self.assertTrue((catalog / "catalog.pdf").is_file())


class ChromaPipelineTests(unittest.TestCase):
    def test_retrieves_catalog_record_and_returns_its_citation(self) -> None:
        class FakeEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        class FakeChat:
            def invoke(self, messages):
                return AIMessage(content="A space adventure [ANIME-00001].")

        with tempfile.TemporaryDirectory() as directory:
            rag = RAGPipeline(
                llm=FakeChat(),
                embedding_provider=FakeEmbeddings(),
                persist_directory=Path(directory) / "chroma",
            )
            document = Document(
                page_content="Space adventure with a pilot and a crew.",
                metadata={
                    "source_id": "ANIME-00001",
                    "title": "Sample Anime",
                    "main_title": "Sample Show",
                    "chunk_index": 0,
                },
            )
            rag.build_vector_store([document])
            result = rag.answer_question("Recommend a space anime")
            rag.build_vector_store([document])
            record_count = len(rag.vectorstore.get()["ids"])

        self.assertEqual(result["retrieved_source_ids"], ["ANIME-00001"])
        self.assertEqual(result["citations"], ["ANIME-00001"])
        self.assertEqual(result["retrieved_titles"], ["Sample Anime", "Sample Show"])
        self.assertEqual(record_count, 1)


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

    def test_caps_groundedness_judge_calls_at_five(self) -> None:
        class CountingJudge:
            def __init__(self) -> None:
                self.calls = 0

            def invoke(self, messages):
                self.calls += 1
                return AIMessage(content='{"score": 1.0, "reason": "Supported"}')

        judge = CountingJudge()
        evaluator = RAGEvaluator(judge)
        results = [
            {
                "case_id": f"benchmark-{index}",
                "question": "Tell me about this show",
                "answer": "A supported answer [ANIME-00001]",
                "expected_title": "The Sample Anime",
                "expected_character": "Example Character",
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001"],
                "ground_truth": "An independent benchmark description.",
            }
            for index in range(8)
        ]

        frame = evaluator.evaluate_results(results)

        self.assertEqual(judge.calls, 5)
        self.assertEqual(len(frame), 5)

    def test_langfuse_experiment_uses_valid_dataset_page_size(self) -> None:
        import pandas as pd

        class FakeLangfuse:
            def __init__(self) -> None:
                self.page_sizes: list[int] = []

            def get_dataset(self, name, fetch_items_page_size=50):
                self.page_sizes.append(fetch_items_page_size)
                dataset = unittest.mock.Mock()
                dataset.items = []
                dataset.run_experiment.return_value.format.return_value = "experiment"
                return dataset

            def create_dataset(self, **kwargs) -> None:
                pass

            def create_dataset_item(self, **kwargs) -> None:
                pass

        langfuse = FakeLangfuse()
        evaluator = RAGEvaluator(unittest.mock.Mock(), langfuse_client=langfuse)
        evaluation_rows = pd.DataFrame([{"case_id": "benchmark-1", "groundedness": 1.0}])
        rag_results = [
            {
                "case_id": "benchmark-1",
                "question": "Tell me about this show",
                "answer": "A supported answer [ANIME-00001]",
                "expected_title": "The Sample Anime",
                "expected_character": "Example Character",
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001"],
                "ground_truth": "An independent benchmark description.",
            }
        ]

        evaluator.run_langfuse_experiment(evaluation_rows, rag_results, rag_pipeline=None)

        self.assertTrue(langfuse.page_sizes)
        self.assertTrue(all(0 < size <= 100 for size in langfuse.page_sizes))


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


class LangfuseConfigurationTests(unittest.TestCase):
    def test_can_disable_langfuse_even_when_credentials_are_present(self) -> None:
        with (
            patch("rag_pipeline.monitoring.load_dotenv"),
            patch("langfuse.get_client") as get_client,
            patch.dict(
                os.environ,
                {
                    "LANGFUSE_ENABLED": "false",
                    "LANGFUSE_PUBLIC_KEY": "test-public-key",
                    "LANGFUSE_SECRET_KEY": "test-secret-key",
                },
                clear=True,
            ),
        ):
            self.assertIsNone(get_langfuse_client())

        get_client.assert_not_called()

    def test_rejects_loopback_url_in_circleci_with_actionable_error(self) -> None:
        with (
            patch("rag_pipeline.monitoring.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "LANGFUSE_PUBLIC_KEY": "test-public-key",
                    "LANGFUSE_SECRET_KEY": "test-secret-key",
                    "LANGFUSE_BASE_URL": "http://localhost:3000",
                    "CIRCLECI": "true",
                },
                clear=True,
            ),
            self.assertRaisesRegex(ValueError, "CircleCI container"),
        ):
            get_langfuse_client()

    def test_uses_langfuse_host_alias_when_base_url_is_not_set(self) -> None:
        client = unittest.mock.Mock()
        with (
            patch("rag_pipeline.monitoring.load_dotenv"),
            patch(
                "langfuse.get_client",
                return_value=client,
            ) as get_client,
            patch.dict(
                os.environ,
                {
                    "LANGFUSE_PUBLIC_KEY": "test-public-key",
                    "LANGFUSE_SECRET_KEY": "test-secret-key",
                    "LANGFUSE_HOST": "https://us.cloud.langfuse.com",
                },
                clear=True,
            ),
        ):
            os.environ.pop("LANGFUSE_BASE_URL", None)
            self.assertIs(get_langfuse_client(), client)

        get_client.assert_called_once_with()
        client.auth_check.assert_called_once_with()
