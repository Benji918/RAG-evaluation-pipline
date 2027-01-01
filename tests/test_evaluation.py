import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from rag_pipeline.dataloader import AnimeDataLoader
from rag_pipeline.evaluation_data import AnimeBenchmarkLoader
from rag_pipeline.evaluator import RAGEvaluator, _ground_truth_match
from rag_pipeline.monitoring import get_langfuse_client
from rag_pipeline.pipeline import RAGPipeline


class AnimeBenchmarkLoaderTests(unittest.TestCase):
    def test_builds_balanced_csv_grounded_cases_for_indexed_anime(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            pd.DataFrame(
                [
                    {"mal_id": 11, "title": "Red Anime"},
                    {"mal_id": 22, "title": "Blue Anime"},
                    {"mal_id": 33, "title": "Unindexed Anime"},
                ]
            ).to_csv(data / "details.csv", index=False)
            pd.DataFrame(
                [
                    {"anime_mal_id": 11, "character_mal_id": 101, "character_name": "Alice", "role": "Main"},
                    {"anime_mal_id": 11, "character_mal_id": 102, "character_name": "Bob", "role": "Supporting"},
                    {"anime_mal_id": 22, "character_mal_id": 101, "character_name": "Alice", "role": "Main"},
                    {"anime_mal_id": 33, "character_mal_id": 103, "character_name": "Eve", "role": "Main"},
                ]
            ).to_csv(data / "character_anime_works.csv", index=False)
            pd.DataFrame(
                [
                    {"character_mal_id": 101, "nickname": "Ali"},
                    {"character_mal_id": 101, "nickname": "Alice"},
                    {"character_mal_id": 102, "nickname": "Bobby"},
                ]
            ).to_csv(data / "character_nicknames.csv", index=False)
            pd.DataFrame(
                [
                    {"character_mal_id": 101, "name": "Alice"},
                    {"character_mal_id": 102, "name": "Bob"},
                    {"character_mal_id": 103, "name": "Eve"},
                ]
            ).to_csv(data / "characters.csv", index=False)
            pd.DataFrame(
                [
                    {"mal_id": 11, "recommendation_mal_id": 22},
                    {"mal_id": 11, "recommendation_mal_id": 33},
                    {"mal_id": 22, "recommendation_mal_id": 11},
                ]
            ).to_csv(data / "recommendations.csv", index=False)

            with patch(
                "rag_pipeline.evaluation_data.download_dataset", return_value=data
            ):
                results = AnimeBenchmarkLoader(
                    sample_size=4,
                    anime_ids={"11", "22"},
                ).load_data()

        self.assertEqual(len(results), 4)
        self.assertEqual(
            {result["evaluation_type"] for result in results},
            {"character_work", "character_nickname", "character_name", "recommendation"},
        )
        self.assertTrue(
            all(source_id in {"ANIME-11", "ANIME-22"} for result in results
                for source_id in result["expected_source_ids"])
        )
        character_work = next(
            result for result in results if result["evaluation_type"] == "character_work"
        )
        self.assertIn("character ID", character_work["question"])
        recommendation = next(
            result for result in results if result["evaluation_type"] == "recommendation"
        )
        self.assertEqual(recommendation["expected_title"], "Red Anime")
        self.assertEqual(recommendation["expected_answers"], ["Blue Anime"])

    def test_combines_csv_records_by_anime_id_and_exports_csv_and_pdf(self) -> None:
        import pandas as pd

        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        catalog = Path(temporary_directory.name)
        pd.DataFrame(
            [
                {
                    "mal_id": 56036,
                    "title": "Another Anime",
                    "title_japanese": "Another Anime Japanese",
                    "synopsis": "Another description.",
                    "url": "https://example.test/anime/56036",
                    "popularity": 2,
                },
                {
                    "mal_id": 2928,
                    "title": "Sample Anime",
                    "title_japanese": "Sample Anime Japanese",
                    "synopsis": "A catalog-only description.",
                    "url": "https://example.test/anime/2928",
                    "popularity": 1,
                },
            ]
        ).to_csv(catalog / "details.csv", index=False)
        pd.DataFrame(
            [
                {"anime_mal_id": 2928, "character_mal_id": 5781, "character_name": "Atoli", "role": "Main"},
                {"anime_mal_id": 2928, "character_mal_id": 33, "character_name": "Haseo", "role": "Main"},
                {"anime_mal_id": 2928, "character_mal_id": 5781, "character_name": "Atoli", "role": "Main"},
            ]
        ).to_csv(catalog / "character_anime_works.csv", index=False)
        pd.DataFrame(
            [
                {
                    "character_mal_id": 5781,
                    "url": "https://example.test/character/5781",
                    "name": "Atoli",
                    "name_kanji": "アトリ",
                    "image": "https://example.test/atoli.jpg",
                    "favorites": 12,
                    "about": "A character profile.",
                },
                {
                    "character_mal_id": 5781,
                    "url": "https://example.test/character/5781",
                    "name": "Atoli",
                    "name_kanji": "アトリ",
                    "image": "https://example.test/atoli.jpg",
                    "favorites": 12,
                    "about": "A character profile.",
                },
                {
                    "character_mal_id": 33,
                    "url": "https://example.test/character/33",
                    "name": "Haseo",
                    "name_kanji": "ハセヲ",
                    "image": "https://example.test/haseo.jpg",
                    "favorites": 34,
                    "about": "Another character profile.",
                },
            ]
        ).to_csv(catalog / "characters.csv", index=False)

        with (
            patch(
                "rag_pipeline.dataloader.download_dataset", return_value=catalog
            )
        ):
            documents = AnimeDataLoader(
                pdf_path=catalog / "catalog.pdf",
                csv_path=catalog / "catalog.csv",
                chunk_size=10000,
            ).load_data()

        self.assertEqual(len(documents), 2)
        self.assertIn("A catalog-only description.", documents[0].page_content)
        self.assertIn("Character Anime Works:", documents[0].page_content)
        self.assertIn("Characters:", documents[0].page_content)
        self.assertEqual(documents[0].metadata["source_id"], "ANIME-2928")
        self.assertEqual(documents[0].metadata["title"], "Sample Anime")
        self.assertEqual(documents[1].metadata["source_id"], "ANIME-56036")
        self.assertNotIn("question", documents[0].metadata)
        self.assertTrue((catalog / "catalog.pdf").is_file())
        combined = pd.read_csv(catalog / "catalog.csv")
        self.assertEqual(combined["mal_id"].tolist(), [2928, 56036])
        self.assertEqual(combined["title"].tolist(), ["Sample Anime", "Another Anime"])
        self.assertEqual(
            combined.loc[0, "details__title_japanese"],
            "Sample Anime Japanese",
        )
        self.assertEqual(
            combined.loc[0, "details__synopsis"],
            "A catalog-only description.",
        )
        first_relations = json.loads(combined.loc[0, "character_anime_works_json"])
        first_characters = json.loads(combined.loc[0, "characters_json"])
        self.assertEqual(len(first_relations), 2)
        self.assertEqual(len(first_characters), 2)
        self.assertEqual(first_relations[0]["anime_mal_id"], 2928)
        self.assertEqual(first_relations[0]["role"], "Main")
        self.assertEqual(first_characters[0]["url"], "https://example.test/character/33")
        self.assertEqual(combined["mal_id"].nunique(), len(combined))

    def test_every_chunk_carries_the_primary_title_and_anime_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loader = AnimeDataLoader(
                pdf_path=root / "catalog.pdf",
                csv_path=root / "catalog.csv",
                chunk_size=100,
                chunk_overlap=0,
            )
            row = {
                "mal_id": "2928",
                "details": {
                    "mal_id": 2928,
                    "title": "Primary English Title",
                    "title_japanese": "Original Japanese Title",
                    "synopsis": "A long catalog description. " * 30,
                },
                "character_anime_works": [],
                "characters": [],
            }
            with patch.object(loader, "_load_rows", return_value=[row]):
                documents = loader.load_data()

        self.assertGreater(len(documents), 1)
        for document in documents:
            self.assertIn("Source ID: ANIME-2928", document.page_content)
            self.assertIn("Anime title: Primary English Title", document.page_content)
            self.assertEqual(document.metadata["title"], "Primary English Title")
            self.assertEqual(document.metadata["title_japanese"], "Original Japanese Title")


class ChromaPipelineTests(unittest.TestCase):
    def test_source_references_include_anime_titles(self) -> None:
        document = Document(
            page_content="Overlord III context.",
            metadata={
                "source_id": "ANIME-37675",
                "title": "Overlord III",
            },
        )
        self.assertEqual(
            RAGPipeline._source_references([document]),
            ["ANIME-37675 (Overlord III)"],
        )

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
                    "title_japanese": "Sample Show",
                    "chunk_index": 0,
                },
            )
            rag.build_vector_store([document])
            result = rag.answer_question("Recommend a space anime")
            rag.build_vector_store([document])
            record_count = len(rag.vectorstore.get()["ids"])

        self.assertEqual(result["retrieved_source_ids"], ["ANIME-00001"])
        self.assertEqual(
            result["retrieved_source_references"],
            ["ANIME-00001 (Sample Anime)"],
        )
        self.assertEqual(result["citations"], ["ANIME-00001"])
        self.assertEqual(result["retrieved_titles"], ["Sample Anime", "Sample Show"])
        self.assertEqual(record_count, 1)


class CitationAndEvaluationTests(unittest.TestCase):
    def test_ground_truth_matching_handles_exact_and_partial_recommendations(self) -> None:
        self.assertEqual(
            _ground_truth_match(
                "Alice is in Example Anime",
                ["Alice"],
                "character_work",
            ),
            1.0,
        )
        self.assertEqual(
            _ground_truth_match(
                "The supplied catalog does not contain enough evidence.",
                ["Alice"],
                "character_name",
            ),
            0.0,
        )
        self.assertEqual(
            _ground_truth_match(
                "Recommended: Blue Anime and Red Anime",
                ["Blue Anime", "Red Anime", "Green Anime"],
                "recommendation",
            ),
            0.6666666666666666,
        )

    def test_extracts_only_formatted_catalog_citations(self) -> None:
        self.assertEqual(
            RAGPipeline._extract_citations(
                "The story follows a pilot [ANIME-1]. [ANIME-00001] [NOT-A-SOURCE]."
            ),
            ["ANIME-1", "ANIME-00001"],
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
                "expected_answers": ["Supported answer"],
                "expected_source_ids": ["ANIME-00001"],
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001\nAnime title: The Sample Anime"],
                "ground_truth": "An independent benchmark description.",
            },
            {
                "case_id": "benchmark-2",
                "question": "Tell me about another show",
                "answer": "Unsupported answer [ANIME-00001].",
                "expected_title": "Missing Anime",
                "expected_character": "Another Character",
                "expected_answers": ["Correct answer"],
                "expected_source_ids": ["ANIME-00002"],
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001\nAnime title: The Sample Anime"],
                "ground_truth": "A second independent benchmark description.",
            },
        ]

        frame = evaluator.evaluate_results(results)
        self.assertEqual(frame["retrieval_title_hit_at_k"].tolist(), [1.0, 0.0])
        self.assertEqual(frame["ground_truth_match"].tolist(), [1.0, 0.0])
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
                "expected_answers": ["supported answer"],
                "expected_source_ids": ["ANIME-00001"],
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
        evaluation_rows = pd.DataFrame(
            [
                {
                    "case_id": "benchmark-1",
                    "groundedness": 1.0,
                    "ground_truth_match": 1.0,
                    "retrieval_title_hit_at_k": 1.0,
                    "citation_validity": 1.0,
                    "groundedness_reason": "Supported",
                }
            ]
        )
        rag_results = [
            {
                "case_id": "benchmark-1",
                "question": "Tell me about this show",
                "answer": "A supported answer [ANIME-00001]",
                "expected_title": "The Sample Anime",
                "expected_character": "Example Character",
                "expected_answers": ["Supported answer"],
                "expected_source_ids": ["ANIME-00001"],
                "retrieved_titles": ["The Sample Anime"],
                "retrieved_source_ids": ["ANIME-00001"],
                "citations": ["ANIME-00001"],
                "contexts": ["Source ID: ANIME-00001"],
                "ground_truth": "An independent benchmark description.",
                "evaluation_type": "character_name",
                "ground_truth_match": 1.0,
                "retrieval_title_hit_at_k": 1.0,
                "citation_validity": 1.0,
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
                            "ground_truth_match": 1.0,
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
