"""Edge cases of the Pinecone RAG: sections, hybrid fusion, index, ingestion and scripts.

No test calls an API or reads .env: Pinecone and the embeddings are the fakes of
test_pinecone_rag.py. Where the behavior of SDK 10.3.0 matters, the fake uses its own
pieces: the IndexModel that describe_index builds and the check of each vector before upsert.
"""

from __future__ import annotations

import json
import shutil
import unittest
from typing import Any
from unittest import mock

import httpx
import openai
from langchain_core.documents import Document
from pinecone._internal.adapters.indexes_adapter import IndexesAdapter
from pinecone._internal.vector_factory import VectorFactory
from pinecone.errors.exceptions import ApiError, ConflictError
from test_pinecone_rag import (
    SETTINGS,
    FakeIndex,
    FakePinecone,
    IngestedCase,
    KeywordEmbeddings,
    TempDirCase,
    no_sleep,
)

import pinecone_rag.evaluate
import pinecone_rag.ingest
import pinecone_rag.setup_index
import pinecone_rag.system
from pinecone_rag.evaluate import load_golden_set
from pinecone_rag.ingest import HEADING, heading_positions, ingest, load_pages, split_pages
from pinecone_rag.retrievers import ID_KEY, PineconeRetriever, load_namespace_documents
from pinecone_rag.settings import DATA_DIR
from pinecone_rag.setup_index import ensure_index
from pinecone_rag.system import RAGSystem, tokenize

DENSE_1536 = {"values": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}


def index_model(fields: dict[str, Any]) -> Any:
    """The IndexModel that describe_index returns in SDK 10.3.0 for that schema."""
    body = {
        "name": "docs",
        "host": "docs.svc.pinecone.io",
        "deletion_protection": "disabled",
        "status": {"ready": True, "state": "Ready"},
        "schema": {"fields": fields},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    }
    return IndexesAdapter.to_index_model(json.dumps(body).encode())


class SchemaPinecone(FakePinecone):
    """An index that already exists, described with the real IndexModel of the SDK."""

    def __init__(self, fields: dict[str, Any]) -> None:
        super().__init__(dimension=1536)
        self.fields = fields

    def describe_index(self, name: str) -> Any:
        return index_model(self.fields)


class SdkValidatingIndex(FakeIndex):
    """Checks each batch like the SDK's Index.upsert before sending it: an invalid vector
    fails that whole batch, but the earlier batches are already stored."""

    def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        for record in vectors:
            VectorFactory.build(record)
        super().upsert(vectors=vectors, namespace=namespace, show_progress=show_progress)


class FailingSecondBatchIndex(FakeIndex):
    def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        if self.upsert_sizes:
            raise ApiError("Service unavailable", 503)
        super().upsert(vectors=vectors, namespace=namespace, show_progress=show_progress)


class TranslatingEmbeddings(KeywordEmbeddings):
    """Reads the Spanish query like a multilingual model would: 'unión' is 'union'."""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(text.lower().replace("unión", "union"))


class RejectedKeyEmbeddings(KeywordEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise openai_auth_error()

    def embed_query(self, text: str) -> list[float]:
        raise openai_auth_error()


def openai_auth_error() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    return openai.AuthenticationError(
        "Incorrect API key provided", response=httpx.Response(401, request=request), body=None
    )


def page(text: str) -> Document:
    metadata = {"fuente": "g.md", "titulo": "Guía", "pagina": "https://x/g", "categorias": ["a"]}
    return Document(page_content=text, metadata=metadata)


class SectionEdgeCaseTests(unittest.TestCase):
    maxDiff = None

    def test_chunk_starting_with_a_heading_takes_it_as_its_section(self) -> None:
        wrong = {}
        for source in load_pages():
            # Only real headings: a chunk may start with a "# comment" of a code block.
            titles = {title for _, title in heading_positions(source.page_content)}
            for chunk in split_pages([source]):
                match = HEADING.match(chunk.page_content.split("\n", 1)[0])
                title = match.group(2).strip() if match else None
                if title in titles and chunk.metadata["seccion"] != title:
                    wrong[chunk.id] = (title, chunk.metadata["seccion"])
        self.assertEqual(wrong, {}, "chunk: (heading it starts with, stored section)")

    def test_overlap_between_chunks_keeps_the_section(self) -> None:
        def paragraph(tag: str) -> str:
            return (
                f"El párrafo {tag} explica una idea propia del bloque {tag} con varias palabras "
                f"de relleno para llegar a unas cuarenta piezas del tokenizador sin repetir {tag}."
            )

        text = (
            "# Guía\n\nIntro breve.\n\n## Primera\n\n"
            + "\n\n".join(paragraph(f"a{i}") for i in range(20))
            + "\n\n## Segunda\n\n"
            + "\n\n".join(paragraph(f"b{i}") for i in range(20))
        )
        for chunk in split_pages([page(text)]):
            content = chunk.page_content
            expected = "Guía"
            if "párrafo a" in content:
                expected = "Primera"
            if "párrafo b" in content:
                expected = "Segunda"
            with self.subTest(chunk=chunk.id, starts=content[:20]):
                self.assertEqual(chunk.metadata["seccion"], expected)


class HybridEdgeCaseTests(IngestedCase):
    def test_without_lexical_matches_bm25_adds_no_random_chunks(self) -> None:
        query = "¿Qué es una unión discriminada?"
        documents = load_namespace_documents(self.pc.index, "ns")
        vocabulary = {token for doc in documents for token in tokenize(doc.page_content)}
        self.assertFalse(set(tokenize(query)) & vocabulary, "the query shares no word")
        vector = PineconeRetriever(
            index=self.pc.index, embeddings=TranslatingEmbeddings(), namespace="ns"
        )
        system = RAGSystem(vector, documents)
        semantic = {doc.metadata[ID_KEY] for doc in vector.invoke(query)}
        hybrid = [doc.metadata[ID_KEY] for doc in system.search(query)]
        self.assertEqual([id_ for id_ in hybrid if id_ not in semantic], [])


class SetupIndexEdgeCaseTests(unittest.TestCase):
    def test_index_without_a_single_dense_vector_exits_with_a_message(self) -> None:
        schemas = {
            "documents": {"text": {"type": "string", "full_text_search": {}}},
            "two dense": {**DENSE_1536, "other": {**DENSE_1536["values"], "dimension": 768}},
        }
        for name, fields in schemas.items():
            with self.subTest(schema=name), mock.patch("logging.basicConfig"), mock.patch.object(
                pinecone_rag.setup_index, "settings_from_env", return_value=SETTINGS
            ), mock.patch.object(
                pinecone_rag.setup_index, "pinecone_client", return_value=SchemaPinecone(fields)
            ), self.assertRaises(SystemExit):
                pinecone_rag.setup_index.main()

    def test_index_created_meanwhile_by_another_process_is_reused(self) -> None:
        class RacingPinecone(FakePinecone):
            def has_index(self, name: str) -> bool:
                return False

            def create_index(self, **kwargs: Any) -> None:
                self.dimension = 1536
                raise ConflictError(f"Resource {kwargs['name']} already exists")

        pc = RacingPinecone()
        self.assertFalse(ensure_index(pc, "docs", sleep=no_sleep))

    def test_existing_index_described_by_the_sdk_is_reused(self) -> None:
        self.assertFalse(ensure_index(SchemaPinecone(DENSE_1536), "docs", sleep=no_sleep))
        sparse = {"sparse": {"type": "sparse_vector", "metric": "dotproduct"}}
        with self.assertRaisesRegex(ValueError, "dimensión None"):
            ensure_index(SchemaPinecone(sparse), "docs", sleep=no_sleep)


class IngestEdgeCaseTests(TempDirCase):
    def copy_dataset(self, extra: dict[str, str]) -> tuple[Any, Any]:
        data = self.tmp / "data"
        shutil.copytree(DATA_DIR, data)
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        for name, text in extra.items():
            (data / name).write_text(text, encoding="utf-8")
            manifest[name] = {"titulo": name, "pagina": f"https://x/{name}", "categorias": ["a"]}
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data, data / "manifest.json"

    def test_accented_file_name_fails_before_uploading_anything(self) -> None:
        accented = {"índice.md": "# Índice\n\nGuía de la documentación."}
        data, manifest = self.copy_dataset(accented)
        pc = FakePinecone()
        pc.index = SdkValidatingIndex()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        with self.assertRaisesRegex(ValueError, "índice.md"):
            ingest(data_dir=data, manifest_path=manifest, **kwargs)
        self.assertEqual(pc.index.namespaces, {})

    def test_index_of_another_dimension_spends_no_embeddings_and_uploads_nothing(self) -> None:
        pc = FakePinecone(dimension=768)
        embeddings = KeywordEmbeddings()
        with self.assertRaisesRegex(ValueError, "768"):
            ingest(settings=SETTINGS, pc=pc, embeddings=embeddings, sleep=no_sleep)
        self.assertEqual((embeddings.embedded, pc.index.namespaces), (0, {}))

    def test_reingest_leaves_other_namespaces_alone(self) -> None:
        pc = FakePinecone()
        other = {"id": "validators.md#0", "values": [1.0] * 1536, "metadata": {"text": "mío"}}
        pc.index.upsert(vectors=[other], namespace="otro-ns")
        ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        self.assertEqual(pc.index.namespaces["otro-ns"], {"validators.md#0": other})

    def test_reingest_without_changes_is_idempotent(self) -> None:
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        first = ingest(**kwargs)
        before = json.dumps(pc.index.namespaces, sort_keys=True)
        second = ingest(**kwargs)
        self.assertEqual((second.chunks, second.deleted), (first.chunks, 0))
        self.assertEqual(json.dumps(pc.index.namespaces, sort_keys=True), before)

    def test_failed_batch_deletes_nothing_already_stored(self) -> None:
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        ingest(**kwargs)
        old = dict(pc.index.namespaces["ns"])
        old["viejo.md#0"] = {"id": "viejo.md#0", "values": [1.0] * 1536, "metadata": {"text": "x"}}
        failing = FailingSecondBatchIndex()
        failing.namespaces = {"ns": dict(old)}
        pc.index = failing
        with self.assertRaises(ApiError):
            ingest(**kwargs)
        self.assertEqual(set(failing.namespaces["ns"]), set(old))


class ScriptEdgeCaseTests(IngestedCase):
    def test_rejected_openai_key_while_ingesting_exits_with_a_message(self) -> None:
        with mock.patch("logging.basicConfig"), mock.patch.object(
            pinecone_rag.ingest, "settings_from_env", return_value=SETTINGS
        ), mock.patch.object(
            pinecone_rag.ingest, "pinecone_client", return_value=FakePinecone()
        ), mock.patch.object(
            pinecone_rag.ingest, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), self.assertRaises(SystemExit):
            pinecone_rag.ingest.main()

    def test_rejected_openai_key_while_evaluating_exits_with_a_message(self) -> None:
        with mock.patch("logging.basicConfig"), mock.patch.object(
            pinecone_rag.system, "settings_from_env", return_value=SETTINGS
        ), mock.patch.object(
            pinecone_rag.system, "pinecone_client", return_value=self.pc
        ), mock.patch.object(
            pinecone_rag.system, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), self.assertRaises(SystemExit):
            pinecone_rag.evaluate.main()


class GoldenSetEdgeCaseTests(TempDirCase):
    def test_invalid_shapes_raise_valueerror(self) -> None:
        path = self.tmp / "golden.json"
        broken_sets = (
            {"pregunta": "p", "documento_id_esperado": "a.md"},
            ["p"],
            [None],
            [{"pregunta": ["p"], "documento_id_esperado": "a.md"}],
            [{"pregunta": "p", "documento_id_esperado": ["a.md", 3]}],
            [{"pregunta": "p", "documento_id_esperado": [""]}],
            [{"pregunta": "p", "documento_id_esperado": {"a.md": 1}}],
        )
        for broken in broken_sets:
            with self.subTest(broken=broken):
                path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_golden_set(path)


if __name__ == "__main__":
    unittest.main()
