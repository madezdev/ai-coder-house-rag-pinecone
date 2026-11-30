"""Ingestion: Pydantic docs -> token chunks -> OpenAI embeddings -> a Pinecone namespace.

``python -m pinecone_rag.ingest`` leaves the namespace holding exactly the current chunks.
"""

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from openai import OpenAIError
from pinecone import Pinecone
from pinecone.exceptions import PineconeException

from .retrievers import ID_PREFIX, TEXT_KEY, list_ids
from .settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    DIMENSION,
    MANIFEST_PATH,
    Settings,
    embeddings_for,
    pinecone_client,
    settings_from_env,
)
from .setup_index import ensure_index

logger = logging.getLogger(__name__)

TOKEN_ENCODING = "cl100k_base"
UPSERT_BATCH = 100
DELETE_BATCH = 1000
# Pinecone's limit per record is 40 KB; the chunk text is most of it.
MAX_METADATA_BYTES = 40_000
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*(?:\{[^}]*\})?\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class IngestResult:
    pages: int
    chunks: int
    deleted: int


def load_pages(data_dir: Path = DATA_DIR, manifest_path: Path = MANIFEST_PATH) -> list[Document]:
    """One Document per Markdown page, with the source, page URL and categories of the manifest."""
    manifest = _read_manifest(manifest_path)
    paths = sorted(
        path for path in data_dir.glob("*.md") if path.is_file() and not path.name.startswith(".")
    )
    if not paths:
        raise ValueError(f"No hay archivos .md en {data_dir}")
    if non_ascii := [path.name for path in paths if not path.name.isascii()]:
        # The file name becomes the vector id, and Pinecone only accepts ASCII ids.
        raise ValueError(f"Renombra sin tildes ni eñes: {', '.join(non_ascii)}")
    names = {path.name for path in paths}
    if missing := sorted(names - manifest.keys()):
        raise ValueError(f"Faltan en {manifest_path.name}: {', '.join(missing)}")
    if orphans := sorted(manifest.keys() - names):
        raise ValueError(f"{manifest_path.name} nombra archivos que no están: {', '.join(orphans)}")
    pages = []
    for path in paths:
        entry = manifest[path.name]
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError(f"{path.name} está vacío")
        metadata = {
            "fuente": path.name,
            "titulo": entry["titulo"],
            "pagina": entry["pagina"],
            "categorias": list(entry["categorias"]),
        }
        pages.append(Document(page_content=text, metadata=metadata))
    return pages


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path.name} tiene que ser un objeto {{archivo: datos}}")
    for name, entry in manifest.items():
        valid = (
            isinstance(entry, dict)
            and isinstance(entry.get("titulo"), str)
            and isinstance(entry.get("pagina"), str)
            and isinstance(entry.get("categorias"), list)
            and entry["categorias"]
            and all(isinstance(tag, str) and tag for tag in entry["categorias"])
        )
        if not valid:
            raise ValueError(f"{path.name}: {name} necesita titulo, pagina y categorias")
    return manifest


def build_splitter() -> RecursiveCharacterTextSplitter:
    """Counts tokens and cuts at Markdown headings first, then paragraphs, lines and words."""
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=TOKEN_ENCODING,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
        is_separator_regex=True,
        disallowed_special=(),
    )


def split_pages(pages: list[Document]) -> list[Document]:
    splitter = build_splitter()
    chunks = []
    for page in pages:
        text = page.page_content
        headings = heading_positions(text)
        # Cutting at code fences can leave a chunk that is only a closing ```.
        pieces = [
            chunk
            for chunk in splitter.split_documents([page])
            if any(char.isalnum() for char in chunk.page_content)
        ]
        cursor = 0
        for index, chunk in enumerate(pieces):
            # The splitter's add_start_index subtracts the overlap in tokens as if it were
            # characters and returns -1, so the offset is searched from the previous chunk on.
            start = text.find(chunk.page_content, cursor)
            if start < 0:
                start = max(text.find(chunk.page_content), 0)
            cursor = start + 1
            end = start + len(chunk.page_content)
            chunk.id = f"{ID_PREFIX}{page.metadata['fuente']}#{index}"
            chunk.metadata["fragmento"] = index
            chunk.metadata["seccion"] = section_for(headings, start, end, page.metadata["titulo"])
            chunks.append(chunk)
    return chunks


def heading_positions(text: str) -> list[tuple[int, str]]:
    """Offsets and titles of the Markdown headings, skipping the ``#`` comments of code blocks."""
    positions = []
    offset = 0
    in_code = False
    for line in text.splitlines(keepends=True):
        if FENCE.match(line):
            in_code = not in_code
        elif not in_code and (match := HEADING.match(line)):
            positions.append((offset, match.group(2).strip()))
        offset += len(line)
    return positions


def section_for(headings: list[tuple[int, str]], start: int, end: int, default: str) -> str:
    """The first heading inside the chunk, or the one still open where the chunk starts.

    The overlap can start a chunk with the tail of the previous section; the heading that
    follows says better what the chunk is about.
    """
    inside = [title for position, title in headings if start <= position < end]
    if inside:
        return inside[0]
    before = [title for position, title in headings if position < start]
    return before[-1] if before else default


def to_records(chunks: list[Document], vectors: list[list[float]]) -> list[dict[str, Any]]:
    if len(vectors) != len(chunks):
        raise ValueError(f"Se pidieron {len(chunks)} embeddings y llegaron {len(vectors)}")
    records = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        if len(vector) != DIMENSION:
            raise ValueError(f"El embedding de {chunk.id} tiene {len(vector)} dimensiones")
        metadata = {TEXT_KEY: chunk.page_content, **chunk.metadata}
        size = len(json.dumps(metadata, ensure_ascii=False).encode())
        if size > MAX_METADATA_BYTES:
            raise ValueError(f"La metadata de {chunk.id} ocupa {size} bytes")
        records.append({"id": chunk.id, "values": vector, "metadata": metadata})
    return records


def ingest(
    *,
    settings: Settings | None = None,
    pc: Pinecone | None = None,
    embeddings: Embeddings | None = None,
    data_dir: Path = DATA_DIR,
    manifest_path: Path = MANIFEST_PATH,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestResult:
    pages = load_pages(data_dir, manifest_path)
    chunks = split_pages(pages)
    settings = settings or settings_from_env()
    pc = pc or pinecone_client(settings)
    embeddings = embeddings or embeddings_for(settings)
    ensure_index(pc, settings.index_name, sleep=sleep)
    index = pc.Index(host=pc.describe_index(settings.index_name).host)

    records = to_records(chunks, embeddings.embed_documents([c.page_content for c in chunks]))
    for start in range(0, len(records), UPSERT_BATCH):
        batch = records[start : start + UPSERT_BATCH]
        index.upsert(vectors=batch, namespace=settings.namespace, show_progress=False)

    # Ids are prefix + file#n, so a page that got shorter leaves chunks that no longer exist.
    stale = sorted(set(list_ids(index, settings.namespace)) - {chunk.id for chunk in chunks})
    for start in range(0, len(stale), DELETE_BATCH):
        index.delete(ids=stale[start : start + DELETE_BATCH], namespace=settings.namespace)
    logger.info(
        "Subidos %d fragmentos de %d páginas a %s/%s; borrados %d viejos",
        len(chunks),
        len(pages),
        settings.index_name,
        settings.namespace,
        len(stale),
    )
    return IngestResult(pages=len(pages), chunks=len(chunks), deleted=len(stale))


def wait_for_count(
    index: Any,
    namespace: str,
    expected: int,
    *,
    timeout_s: float = 60.0,
    poll_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Writes are eventually consistent: wait until the namespace reports every vector."""
    waited = 0.0
    while True:
        summary = index.describe_index_stats().namespaces.get(namespace)
        count = summary.vector_count if summary else 0
        if count == expected or waited >= timeout_s:
            return count
        sleep(poll_s)
        waited += poll_s


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = settings_from_env()
        pc = pinecone_client(settings)
        result = ingest(settings=settings, pc=pc)
        index = pc.Index(host=pc.describe_index(settings.index_name).host)
        count = wait_for_count(index, settings.namespace, result.chunks)
    except (OSError, ValueError, TimeoutError, PineconeException, OpenAIError) as exc:
        raise SystemExit(f"No se pudo indexar: {exc}") from exc
    print(
        f"{result.chunks} fragmentos de {result.pages} páginas en "
        f"{settings.index_name}/{settings.namespace} ({count} visibles, {result.deleted} borrados)"
    )


if __name__ == "__main__":
    main()
