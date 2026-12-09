"""Settings of the Pinecone RAG: .env keys, index shape, namespace and chunking."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
DATA_DIR = ROOT / "data_pydantic"
MANIFEST_PATH = DATA_DIR / "manifest.json"
GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"

EMBEDDING_MODEL = "text-embedding-3-small"
DIMENSION = 1536
METRIC = "cosine"
CLOUD = "aws"
# The only region the free Starter plan allows for serverless indexes.
REGION = "us-east-1"
DEFAULT_NAMESPACE = "pydantic-docs"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
TOP_K = 5

REQUIRED_KEYS = ("PINECONE_API_KEY", "OPENAI_API_KEY", "INDEX_NAME")
INDEX_NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$")
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Settings:
    # repr=False keeps the keys out of logs, tracebacks and test diffs.
    pinecone_api_key: str = field(repr=False)
    openai_api_key: str = field(repr=False)
    index_name: str
    namespace: str


def settings_from_env(path: Path = ENV_PATH) -> Settings:
    if not path.is_file():
        raise ValueError(f"Falta {path.name}; copia .env.example y completa las claves")
    values = dotenv_values(path)
    if missing := [key for key in REQUIRED_KEYS if not (values.get(key) or "").strip()]:
        raise ValueError(f"Faltan en .env: {', '.join(missing)}")
    index_name = values["INDEX_NAME"].strip()
    if not INDEX_NAME_PATTERN.match(index_name):
        raise ValueError(
            f"INDEX_NAME={index_name!r} no es válido: Pinecone acepta minúsculas, números y "
            "guiones, hasta 45 caracteres"
        )
    namespace = (values.get("PINECONE_NAMESPACE") or "").strip() or DEFAULT_NAMESPACE
    if not NAMESPACE_PATTERN.match(namespace):
        raise ValueError(f"PINECONE_NAMESPACE={namespace!r} no es válido")
    return Settings(
        pinecone_api_key=values["PINECONE_API_KEY"].strip(),
        openai_api_key=values["OPENAI_API_KEY"].strip(),
        index_name=index_name,
        namespace=namespace,
    )


def configure_logging() -> None:
    """Shows the steps of the scripts; the SDKs log every HTTP call at INFO and would bury them."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    for sdk in ("httpx", "pinecone"):
        logging.getLogger(sdk).setLevel(logging.WARNING)


def pinecone_client(settings: Settings) -> Pinecone:
    return Pinecone(api_key=settings.pinecone_api_key)


def embeddings_for(settings: Settings) -> OpenAIEmbeddings:
    """The single model used to index and to query, so both live in the same vector space."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL, api_key=settings.openai_api_key, timeout=30, max_retries=2
    )
