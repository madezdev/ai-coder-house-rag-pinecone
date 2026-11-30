"""Vector retriever over Pinecone and the helpers that read the chunks stored there."""

import asyncio
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

# The chunk text lives in the metadata, so a query needs no second database.
TEXT_KEY = "text"
# Both retrievers tag each chunk with its Pinecone id; the ensemble merges on it.
ID_KEY = "chunk_id"
# Every id this project writes starts with it, so cleaning up or reading the namespace
# never touches vectors that someone else stored there.
ID_PREFIX = "pydantic/"
FETCH_BATCH = 100


class PineconeRetriever(BaseRetriever):
    index: Any
    embeddings: Embeddings
    namespace: str
    k: int = Field(default=10, ge=1, le=100)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self._search(self.embeddings.embed_query(query))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = await self.embeddings.aembed_query(query)
        # The Pinecone client is synchronous; the thread keeps the event loop free.
        return await asyncio.to_thread(self._search, vector)

    def _search(self, vector: list[float]) -> list[Document]:
        response = self.index.query(
            vector=vector, top_k=self.k, namespace=self.namespace, include_metadata=True
        )
        return [
            record_to_document(match.id, match.metadata, score=match.score)
            for match in response.matches
        ]


def record_to_document(record_id: str, metadata: dict[str, Any] | None, **extra: Any) -> Document:
    fields = dict(metadata or {})
    text = fields.pop(TEXT_KEY, None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"El vector {record_id} no tiene el texto del fragmento en la metadata")
    return Document(id=record_id, page_content=text, metadata={**fields, ID_KEY: record_id, **extra})


def list_ids(index: Any, namespace: str) -> Iterator[str]:
    for page in index.list(namespace=namespace, prefix=ID_PREFIX):
        for item in page:
            if item.id:
                yield item.id


def load_namespace_documents(index: Any, namespace: str) -> list[Document]:
    """Every chunk of the namespace, rebuilt from the text stored in its metadata."""
    ids = sorted(list_ids(index, namespace))
    documents = []
    for start in range(0, len(ids), FETCH_BATCH):
        response = index.fetch(ids=ids[start : start + FETCH_BATCH], namespace=namespace)
        documents.extend(
            record_to_document(record_id, vector.metadata)
            for record_id, vector in sorted(response.vectors.items())
        )
    return documents
