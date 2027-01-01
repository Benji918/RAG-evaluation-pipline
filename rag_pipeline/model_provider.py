import os

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

ALIBABA_BASE_URL = (
    "https://ws-l8wcqnu61g33xnkv.us-east-1.maas.aliyuncs.com/compatible-mode/v1"
)


def _credentials() -> tuple[str, str]:
    api_key = os.getenv("ALIBABA_API_KEY")
    if not api_key:
        raise ValueError("ALIBABA_API_KEY environment variable is required")
    return api_key, os.getenv("ALIBABA_BASE_URL", ALIBABA_BASE_URL).rstrip("/")


class LLMProvider:
    """Creates chat models through Alibaba's OpenAI-compatible endpoint."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("RAG_MODEL", "qwen-plus")

    def get_llm(self) -> BaseChatModel:
        api_key, base_url = _credentials()
        return ChatOpenAI(
            model=self.model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
        )


class EmbeddingProvider:
    """Creates normalized embeddings locally with a lightweight Sentence Transformers model."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )

    def get_embedding_provider(self) -> Embeddings:
        # Small transformer models contend on high core counts; capping threads
        # roughly doubles CPU encoding throughput. Override with TORCH_NUM_THREADS.
        import torch

        torch_threads = int(
            os.getenv("TORCH_NUM_THREADS", str(min(4, os.cpu_count() or 1)))
        )
        if torch_threads > 0:
            torch.set_num_threads(torch_threads)
        model_kwargs = {}
        if token := os.getenv("HF_TOKEN"):
            model_kwargs["token"] = token
        return HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs=model_kwargs,
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
            },
        )