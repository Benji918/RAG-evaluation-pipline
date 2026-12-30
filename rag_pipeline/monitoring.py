import logging
import os

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def get_langfuse_client():
    load_dotenv(".env")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key and not secret_key:
        logger.warning(
            "Langfuse keys are not configured; tracing and remote experiments are disabled"
        )
        return None
    if not public_key or not secret_key:
        raise ValueError("Set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")

    os.environ.setdefault("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    from langfuse import get_client

    langfuse = get_client()
    langfuse.auth_check()
    return langfuse
