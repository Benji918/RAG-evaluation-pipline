import hashlib
import json
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

PROMPT_NAME = "anime-rag-answer"
PROMPT_LABEL = os.getenv("LANGFUSE_PROMPT_LABEL", "production")
# Chroma limits each write to SQLite's max variable count / columns per row
# (5461 for local SQLite), so large indexing runs must be split into batches.
ADD_BATCH_SIZE = int(os.getenv("CHROMA_ADD_BATCH_SIZE", "1024"))
CHAT_PROMPT = [
    {
        "role": "system",
        "content": (
            "You are an anime catalog assistant. Answer anime questions and provide "
            "recommendations using only the supplied catalog context. For recommendations, "
            "explain which supplied genres, themes, or synopsis details make each title relevant. "
            "Do not synthesize an answer from similarity alone when the question asks for a "
            "specific fact or relationship that is not present in the supplied context. "
            "If the required character, nickname, anime recommendation, or relationship is "
            "missing, clearly state: \"I do not have enough evidence in the supplied catalog "
            "context to answer that.\" "
            "Cite every factual claim with its exact source ID in square brackets, such as "
            "[ANIME-2928]. Never invent titles, ratings, release years, plot details, or citations. "
            "If the catalog does not contain enough evidence, say so clearly.\n\n"
            "Catalog context:\n{{context}}"
        ),
    },
    {"role": "user", "content": "{{question}}"},
]


class RAGPipeline:
    """Chroma-backed anime RAG with inline citations and Langfuse traces."""

    def __init__(
        self,
        llm: BaseChatModel,
        embedding_provider: Embeddings,
        langfuse_client: Any | None = None,
        collection_name: str = "anime-catalog",
        persist_directory: str | Path = "artifacts/chroma_db",
        search_k: int = 5,
    ) -> None:
        self.llm = llm
        self.embedding_provider = embedding_provider
        self.langfuse = langfuse_client
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self.search_k = search_k
        self.vectorstore: Chroma | None = None
        self.prompt = self._load_prompt() if self.langfuse else None

    def _load_prompt(self) -> Any:
        from langfuse.api.commons.errors.not_found_error import NotFoundError

        try:
            return self.langfuse.get_prompt(PROMPT_NAME, label=PROMPT_LABEL, type="chat")
        except NotFoundError:
            logger.info("Creating initial Langfuse prompt version %s", PROMPT_NAME)
            return self.langfuse.create_prompt(
                name=PROMPT_NAME,
                type="chat",
                prompt=CHAT_PROMPT,
                labels=[PROMPT_LABEL],
                commit_message="Initial anime RAG prompt",
            )

    def build_vector_store(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("Cannot build the anime vector store without documents")
        embedding_model = getattr(self.embedding_provider, "model_name", "") or ""
        ids = [
            hashlib.sha256(
                f"{embedding_model}:"
                f"{document.metadata.get('source_id', '')}:"
                f"{document.metadata.get('chunk_index', 0)}:"
                f"{document.page_content}".encode("utf-8")
            ).hexdigest()
            for document in documents
        ]
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_provider,
        )
        existing_ids = set(self.vectorstore.get(include=["metadatas"])["ids"])
        expected_ids = set(ids)
        stale_ids = existing_ids.difference(expected_ids)
        if stale_ids:
            stale_list = list(stale_ids)
            for start in range(0, len(stale_list), ADD_BATCH_SIZE):
                self.vectorstore.delete(ids=stale_list[start : start + ADD_BATCH_SIZE])
        missing_ids = expected_ids.difference(existing_ids)
        if missing_ids:
            new_documents = [
                document for document, document_id in zip(documents, ids)
                if document_id in missing_ids
            ]
            new_ids = [
                document_id for document_id in ids if document_id in missing_ids
            ]
            max_batch_size = getattr(
                self.vectorstore._client, "get_max_batch_size", lambda: ADD_BATCH_SIZE
            )()
            batch_size = max(1, min(ADD_BATCH_SIZE, max_batch_size))
            total_batches = (len(new_documents) + batch_size - 1) // batch_size
            for batch_index, start in enumerate(range(0, len(new_documents), batch_size), start=1):
                self.vectorstore.add_documents(
                    new_documents[start : start + batch_size],
                    ids=new_ids[start : start + batch_size],
                )
                logger.info(
                    "Embedded and indexed batch %s/%s (%s chunks)",
                    batch_index,
                    total_batches,
                    min(batch_size, len(new_documents) - start),
                )
        logger.info(
            "Chroma collection %s now contains %s anime chunks",
            self.collection_name,
            len(expected_ids),
        )

    def _retrieve(self, question: str) -> list[Document]:
        if self.vectorstore is None:
            raise RuntimeError("Build the Chroma vector store before querying")
        return self.vectorstore.similarity_search(question, k=self.search_k)

    @staticmethod
    def _source_ids(documents: list[Document]) -> list[str]:
        return list(dict.fromkeys(str(document.metadata["source_id"]) for document in documents))

    @staticmethod
    def _source_references(documents: list[Document]) -> list[str]:
        references = []
        for document in documents:
            source_id = str(document.metadata["source_id"])
            title = str(document.metadata["title"]).strip()
            reference = f"{source_id} ({title})" if title else source_id
            if reference not in references:
                references.append(reference)
        return references

    def _messages(self, question: str, documents: list[Document]) -> list[dict[str, str]]:
        context = "\n\n".join(
            f"[{document.metadata['source_id']}] {document.page_content}"
            for document in documents
        )
        if self.prompt is not None:
            return self.prompt.compile(context=context, question=question)
        return [
            {
                "role": "system",
                "content": CHAT_PROMPT[0]["content"].replace("{{context}}", context),
            },
            {"role": "user", "content": question},
        ]

    def answer_question(self, question: str, session_id: str | None = None) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if self.langfuse is None:
            return self._generate_answer(question)

        if session_id:
            from langfuse import propagate_attributes

            session_context = propagate_attributes(session_id=session_id)
        else:
            session_context = nullcontext()

        with session_context:
            with self.langfuse.start_as_current_observation(
                as_type="span",
                name="anime-rag-chat",
                input={"question": question},
                metadata={"collection": self.collection_name},
            ) as trace:
                result = self._generate_answer(question)
                trace.update(
                    output={"answer": result["answer"]},
                    metadata={
                        "retrieved_source_ids": result["retrieved_source_ids"],
                        "citations": result["citations"],
                        "prompt_name": PROMPT_NAME,
                        "prompt_version": getattr(self.prompt, "version", None),
                    },
                )
                return result

    def _generate_answer(self, question: str) -> dict[str, Any]:
        if self.langfuse is None:
            documents = self._retrieve(question)
        else:
            with self.langfuse.start_as_current_observation(
                as_type="retriever",
                name="retrieve-anime-context",
                input={"query": question, "top_k": self.search_k},
            ) as retrieval:
                documents = self._retrieve(question)
                retrieval.update(
                    output=[
                        {
                            "source_id": document.metadata["source_id"],
                            "title": document.metadata["title"],
                            "content": document.page_content,
                        }
                        for document in documents
                    ]
                )

        messages = self._messages(question, documents)
        if self.langfuse is None:
            response = self.llm.invoke(messages)
        else:
            generation_args: dict[str, Any] = {
                "as_type": "generation",
                "name": "generate-anime-answer",
                "model": getattr(self.llm, "model_name", None),
                "input": messages,
            }
            if self.prompt is not None:
                generation_args["prompt"] = self.prompt
            with self.langfuse.start_as_current_observation(**generation_args) as generation:
                response = self.llm.invoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                generation.update(
                    output=response.content,
                    usage_details={
                        "input": usage.get("input_tokens", 0),
                        "output": usage.get("output_tokens", 0),
                    },
                )

        answer = response.content if isinstance(response.content, str) else json.dumps(response.content)
        citations = self._extract_citations(answer)
        return {
            "question": question,
            "answer": answer,
            "contexts": [document.page_content for document in documents],
            "retrieved_source_ids": self._source_ids(documents),
            "retrieved_source_references": self._source_references(documents),
            "retrieved_titles": list(
                dict.fromkeys(
                    title
                    for document in documents
                    for title in (
                        str(document.metadata["title"]),
                        str(document.metadata.get("title_japanese", "")),
                    )
                    if title
                )
            ),
            "citations": citations,
        }

    @staticmethod
    def _extract_citations(answer: str) -> list[str]:
        import re

        return list(dict.fromkeys(re.findall(r"\[(ANIME-\d+)\]", answer)))

    def run_queries(self, queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for item in queries:
            result = self.answer_question(item["question"])
            result.update(
                case_id=item["case_id"],
                expected_title=item["expected_title"],
                expected_character=item["expected_character"],
                ground_truth=item["ground_truth"],
                expected_answers=item.get("expected_answers", [item["ground_truth"]]),
                expected_source_ids=item.get("expected_source_ids", []),
                evaluation_type=item.get("evaluation_type", ""),
            )
            results.append(result)
        return results