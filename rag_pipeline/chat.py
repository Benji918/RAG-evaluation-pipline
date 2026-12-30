import logging
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from rag_pipeline.dataloader import AnimeDataLoader
from rag_pipeline.model_provider import EmbeddingProvider, LLMProvider
from rag_pipeline.monitoring import get_langfuse_client
from rag_pipeline.pipeline import RAGPipeline

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


def main() -> None:
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    documents = AnimeDataLoader(
        sample_size=int(os.getenv("DOCUMENTS_SAMPLE_SIZE", "500")),
        pdf_path=artifacts_dir / "anime_catalog_sample.pdf",
    ).load_data()
    langfuse = get_langfuse_client()
    try:
        rag = RAGPipeline(
            llm=LLMProvider(os.getenv("RAG_MODEL", "qwen-plus")).get_llm(),
            embedding_provider=EmbeddingProvider().get_embedding_provider(),
            langfuse_client=langfuse,
            persist_directory=artifacts_dir / "chroma_db",
            search_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        )
        rag.build_vector_store(documents)
        session_id = str(uuid.uuid4())
        print("Anime RAG chat ready. Ask a question or request recommendations; type 'exit' to quit.")
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            answer = rag.answer_question(question, session_id=session_id)
            print(f"\nAssistant: {answer['answer']}")
            if answer["citations"]:
                print(f"Sources: {', '.join(answer['citations'])}")
    finally:
        if langfuse is not None:
            langfuse.flush()


if __name__ == "__main__":
    main()
