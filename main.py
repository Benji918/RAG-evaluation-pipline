import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from rag_pipeline.dataloader import AnimeDataLoader
from rag_pipeline.evaluation_data import AnimeBenchmarkLoader
from rag_pipeline.evaluator import RAGEvaluator
from rag_pipeline.model_provider import EmbeddingProvider, LLMProvider
from rag_pipeline.monitoring import get_langfuse_client
from rag_pipeline.pipeline import RAGPipeline
from rag_pipeline.reporting import write_evaluation_reports

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_evaluation() -> None:
    document_sample_size = int(os.getenv("DOCUMENTS_SAMPLE_SIZE", "500"))
    query_sample_size = int(os.getenv("QUERY_SAMPLE_SIZE", "5"))
    if document_sample_size < 1 or query_sample_size < 1:
        raise ValueError("DOCUMENTS_SAMPLE_SIZE and QUERY_SAMPLE_SIZE must be positive")

    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    loader = AnimeDataLoader(
        sample_size=document_sample_size,
        pdf_path=artifacts_dir / "anime_catalog_sample.pdf",
        csv_path=artifacts_dir / "anime_catalog.csv",
    )
    documents = loader.load_data()
    indexed_anime_ids = {
        str(document.metadata["anime_id"]) for document in documents
    }
    evaluation_queries = AnimeBenchmarkLoader(
        sample_size=query_sample_size,
        anime_ids=indexed_anime_ids,
    ).load_data()
    if not evaluation_queries:
        raise ValueError("The downloaded anime catalog produced no evaluation queries")

    langfuse = get_langfuse_client()
    try:
        llm = LLMProvider(os.getenv("RAG_MODEL", "qwen-plus")).get_llm()
        embedding_provider = EmbeddingProvider()
        logger.info("Loading embedding model %s", embedding_provider.model_name)
        embeddings = embedding_provider.get_embedding_provider()
        logger.info("Embedding model loaded")
        evaluator_llm = LLMProvider(
            os.getenv("RAG_JUDGE_MODEL", os.getenv("RAG_MODEL", "qwen-plus"))
        ).get_llm()

        rag = RAGPipeline(
            llm=llm,
            embedding_provider=embeddings,
            langfuse_client=langfuse,
            persist_directory=artifacts_dir / "chroma_db",
            search_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        )
        logger.info("Building vector store for %s catalog chunks", len(documents))
        rag.build_vector_store(documents)
        logger.info("Running %s evaluation queries", len(evaluation_queries))
        rag_results = rag.run_queries(evaluation_queries)

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with (artifacts_dir / "rag_results.json").open("w", encoding="utf-8") as output_file:
            json.dump(rag_results, output_file, indent=2, ensure_ascii=False)

        evaluator = RAGEvaluator(evaluator_llm=evaluator_llm, langfuse_client=langfuse)
        evaluation_df = evaluator.evaluate_results(rag_results)
        evaluator.run_langfuse_experiment(evaluation_df, rag_results, rag)
        csv_path, chart_path = write_evaluation_reports(evaluation_df, artifacts_dir)
        logger.info("Evaluation CSV: %s", csv_path)
        logger.info("Evaluation chart: %s", chart_path)
        logger.info(
            "Mean scores: %s",
            evaluation_df[
                [
                    "retrieval_title_hit_at_k",
                    "ground_truth_match",
                    "groundedness",
                    "citation_validity",
                ]
            ].mean().round(3).to_dict(),
        )
    finally:
        if langfuse is not None:
            langfuse.flush()


if __name__ == "__main__":
    run_evaluation()