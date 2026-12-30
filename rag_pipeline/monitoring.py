import ipaddress
import logging
import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def _is_loopback_host(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def get_langfuse_client():
    load_dotenv(".env")
    if os.getenv("LANGFUSE_ENABLED", "true").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        logger.info("Langfuse tracing and remote experiments are disabled by configuration")
        return None

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key and not secret_key:
        logger.warning(
            "Langfuse keys are not configured; tracing and remote experiments are disabled"
        )
        return None
    if not public_key or not secret_key:
        raise ValueError("Set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")

    base_url = (
        os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    )
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError(
            "LANGFUSE_BASE_URL must be an absolute HTTP(S) URL reachable from this environment"
        )
    if os.getenv("CIRCLECI") and _is_loopback_host(parsed_url.hostname):
        raise ValueError(
            "LANGFUSE_BASE_URL points to localhost, which is the CircleCI container. "
            "Set it in CircleCI project environment variables or a context to your "
            "reachable Langfuse Cloud or self-hosted URL."
        )

    os.environ["LANGFUSE_BASE_URL"] = base_url.rstrip("/")
    from langfuse import get_client

    langfuse = get_client()
    langfuse.auth_check()
    return langfuse
