"""Pinecone RAG with a Pinecone and embeddings that live in memory: no test calls an API."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import tiktoken
from langchain_core.embeddings import Embeddings

from pinecone_rag import RAGSystem
from pinecone_rag.evaluate import (
    GoldenItem,
    evaluate,
    format_report,
    load_golden_set,
    precision_at_k,
    recall_at_k,
)
from pinecone_rag.ingest import (
    heading_positions,
    ingest,
    load_pages,
    section_for,
    split_pages,
    to_records,
)
from pinecone_rag.retrievers import (
    ID_KEY,
    TEXT_KEY,
    PineconeRetriever,
    load_namespace_documents,
    record_to_document,
)
from pinecone_rag.settings import (
    CHUNK_SIZE,
    DIMENSION,
    MANIFEST_PATH,
    Settings,
    configure_logging,
    settings_from_env,
)
from pinecone_rag.setup_index import ensure_index
from pinecone_rag.system import clean_query

ENCODING = tiktoken.get_encoding("cl100k_base")
KEYWORDS = ("validator", "alias", "union", "strict", "schema", "serializ", "adapter", "dataclass")
SETTINGS = Settings(
    pinecone_api_key="pc-test", openai_api_key="sk-test", index_name="test-index", namespace="ns"
)


class KeywordEmbeddings(Embeddings):
    """Counts a few keywords in the first dimensions, so the ranking is predictable."""

    def __init__(self, dimension: int = DIMENSION) -> None:
        self.dimension = dimension
        self.embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        counts = [lowered.count(keyword) + 0.01 for keyword in KEYWORDS]
        return (counts + [0.0] * self.dimension)[: self.dimension]


class FakeIndex:
    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_sizes: list[int] = []
        self.fetch_sizes: list[int] = []

    def upsert(self, *, vectors: list[dict], namespace: str, show_progress: bool = True) -> None:
        for record in vectors:
            if any(value is None for value in record["metadata"].values()):
                raise ValueError("Pinecone no acepta null en la metadata")
        self.upsert_sizes.append(len(vectors))
        store = self.namespaces.setdefault(namespace, {})
        store.update({record["id"]: record for record in vectors})

    def query(self, *, vector, top_k, namespace, include_metadata) -> SimpleNamespace:
        records = self.namespaces.get(namespace, {}).values()
        scored = sorted(
            ((cosine(vector, record["values"]), record) for record in records),
            key=lambda pair: (-pair[0], pair[1]["id"]),
        )
        return SimpleNamespace(
            matches=[
                SimpleNamespace(id=r["id"], score=score, metadata=dict(r["metadata"]))
                for score, r in scored[:top_k]
            ]
        )

    def list(self, *, namespace: str, prefix: str | None = None):
        ids = sorted(i for i in self.namespaces.get(namespace, {}) if i.startswith(prefix or ""))
        for start in range(0, len(ids), 7):
            yield [SimpleNamespace(id=record_id) for record_id in ids[start : start + 7]]

    def fetch(self, *, ids: list[str], namespace: str) -> SimpleNamespace:
        self.fetch_sizes.append(len(ids))
        store = self.namespaces.get(namespace, {})
        found = {i: SimpleNamespace(metadata=dict(store[i]["metadata"])) for i in ids if i in store}
        return SimpleNamespace(vectors=found)

    def delete(self, *, ids: list[str], namespace: str) -> None:
        for record_id in ids:
            self.namespaces.get(namespace, {}).pop(record_id, None)

    def describe_index_stats(self) -> SimpleNamespace:
        counts = {ns: SimpleNamespace(vector_count=len(v)) for ns, v in self.namespaces.items()}
        return SimpleNamespace(namespaces=counts)


class FakePinecone:
    def __init__(self, *, dimension: int | None = None, ready_after: int = 0) -> None:
        self.index = FakeIndex()
        self.dimension = dimension
        self.metric = "cosine"
        self.ready_after = ready_after
        self.created: list[dict[str, Any]] = []

    def has_index(self, name: str) -> bool:
        return self.dimension is not None

    def create_index(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        self.dimension = kwargs["dimension"]
        self.metric = kwargs["metric"]

    def describe_index(self, name: str) -> SimpleNamespace:
        ready = self.ready_after <= 0
        self.ready_after -= 1
        return SimpleNamespace(
            name=name,
            dimension=self.dimension,
            metric=self.metric,
            host="test.svc.pinecone.io",
            status=SimpleNamespace(ready=ready, state="Ready" if ready else "Initializing"),
        )

    def Index(self, host: str) -> FakeIndex:  # noqa: N802 - same name as the SDK
        return self.index


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def no_sleep(seconds: float) -> None:
    pass


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def write_env(self, **values: str) -> Path:
        path = self.tmp / ".env"
        path.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
        return path

    def write_dataset(self, pages: dict[str, str]) -> tuple[Path, Path]:
        data = self.tmp / "data"
        data.mkdir(exist_ok=True)
        manifest = {}
        for name, text in pages.items():
            (data / name).write_text(text, encoding="utf-8")
            manifest[name] = {"titulo": name, "pagina": f"https://x/{name}", "categorias": ["a"]}
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data, data / "manifest.json"


class SettingsTests(TempDirCase):
    def test_reads_the_keys_and_defaults_the_namespace(self) -> None:
        path = self.write_env(PINECONE_API_KEY="pc", OPENAI_API_KEY="sk", INDEX_NAME="docs-1")
        settings = settings_from_env(path)
        self.assertEqual((settings.index_name, settings.namespace), ("docs-1", "pydantic-docs"))

    def test_names_every_missing_key(self) -> None:
        path = self.write_env(OPENAI_API_KEY="sk", INDEX_NAME=" ")
        with self.assertRaisesRegex(ValueError, "PINECONE_API_KEY, INDEX_NAME"):
            settings_from_env(path)

    def test_rejects_an_index_name_pinecone_would_refuse(self) -> None:
        for name in ("Docs", "docs_1", "-docs", "a" * 46):
            with self.subTest(name=name):
                path = self.write_env(PINECONE_API_KEY="pc", OPENAI_API_KEY="sk", INDEX_NAME=name)
                with self.assertRaisesRegex(ValueError, "INDEX_NAME"):
                    settings_from_env(path)

    def test_missing_env_file(self) -> None:
        with self.assertRaisesRegex(ValueError, ".env"):
            settings_from_env(self.tmp / ".env")

    def test_script_logging_hides_the_http_calls_of_the_sdks(self) -> None:
        for name in ("httpx", "pinecone"):
            self.addCleanup(logging.getLogger(name).setLevel, logging.getLogger(name).level)
        with mock.patch("logging.basicConfig"):
            configure_logging()
        self.assertEqual(logging.getLogger("pinecone").level, logging.WARNING)
        self.assertEqual(logging.getLogger("httpx").level, logging.WARNING)


class SetupIndexTests(unittest.TestCase):
    def test_creates_a_serverless_index_for_the_embeddings_and_waits(self) -> None:
        pc = FakePinecone(ready_after=2)
        sleeps: list[float] = []
        self.assertTrue(ensure_index(pc, "docs", sleep=sleeps.append))
        (call,) = pc.created
        self.assertEqual((call["dimension"], call["metric"]), (1536, "cosine"))
        self.assertEqual((call["spec"].cloud, call["spec"].region), ("aws", "us-east-1"))
        self.assertEqual(len(sleeps), 2)

    def test_reuses_an_index_with_the_same_shape(self) -> None:
        pc = FakePinecone(dimension=1536)
        self.assertFalse(ensure_index(pc, "docs", sleep=no_sleep))
        self.assertEqual(pc.created, [])

    def test_refuses_an_index_of_another_dimension(self) -> None:
        with self.assertRaisesRegex(ValueError, "768.*1536"):
            ensure_index(FakePinecone(dimension=768), "docs", sleep=no_sleep)

    def test_gives_up_when_the_index_never_gets_ready(self) -> None:
        pc = FakePinecone(ready_after=1_000)
        with self.assertRaises(TimeoutError):
            ensure_index(pc, "docs", timeout_s=9, poll_s=3, sleep=no_sleep)


class ChunkingTests(TempDirCase):
    def test_dataset_chunks_fit_the_size_and_pinecone_metadata(self) -> None:
        chunks = split_pages(load_pages())
        self.assertGreater(len(chunks), 50)
        self.assertEqual(len({chunk.id for chunk in chunks}), len(chunks))
        records = to_records(chunks, KeywordEmbeddings().embed_documents(["x"] * len(chunks)))
        for chunk, record in zip(chunks, records, strict=True):
            with self.subTest(chunk=chunk.id):
                tokens = len(ENCODING.encode(chunk.page_content, disallowed_special=()))
                self.assertLessEqual(tokens, CHUNK_SIZE)
                self.assertTrue(any(char.isalnum() for char in chunk.page_content))
                metadata = record["metadata"]
                self.assertEqual(metadata[TEXT_KEY], chunk.page_content)
                self.assertTrue(metadata["pagina"].startswith("https://"))
                self.assertTrue(metadata["categorias"])
                self.assertNotIn(None, metadata.values())

    def test_headings_inside_code_blocks_are_python_comments(self) -> None:
        text = "# Título\n\n```python\n# comentario\nx = 1\n```\n\n## Sección\n"
        self.assertEqual([title for _, title in heading_positions(text)], ["Título", "Sección"])

    def test_section_is_the_first_heading_inside_the_chunk(self) -> None:
        headings = [(0, "A"), (100, "B"), (300, "C")]
        self.assertEqual(section_for(headings, 80, 250, "doc"), "B")
        self.assertEqual(section_for(headings, 120, 250, "doc"), "B")
        self.assertEqual(section_for([], 0, 10, "doc"), "doc")

    def test_heading_anchor_is_not_part_of_the_section(self) -> None:
        self.assertEqual(heading_positions("## Field validators {#fv}\n")[0][1], "Field validators")

    def test_manifest_must_cover_exactly_the_files(self) -> None:
        data, manifest = self.write_dataset({"a.md": "# A\n\ntexto"})
        (data / "b.md").write_text("# B\n\notro", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "b.md"):
            load_pages(data, manifest)
        (data / "b.md").unlink()
        entries = json.loads(manifest.read_text())
        entries["c.md"] = entries["a.md"]
        manifest.write_text(json.dumps(entries))
        with self.assertRaisesRegex(ValueError, "c.md"):
            load_pages(data, manifest)


class IngestTests(TempDirCase):
    def test_uploads_every_chunk_with_its_text_in_batches(self) -> None:
        pc = FakePinecone()
        result = ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        stored = pc.index.namespaces["ns"]
        self.assertEqual(len(stored), result.chunks)
        self.assertTrue(all(size <= 100 for size in pc.index.upsert_sizes))
        record = stored["pydantic/validators.md#0"]
        self.assertEqual(record["metadata"]["fuente"], "validators.md")
        self.assertIn("validators", record["metadata"]["pagina"])
        self.assertNotIn("otro-ns", pc.index.namespaces)

    def test_reingest_removes_chunks_of_a_page_that_got_shorter(self) -> None:
        long_page = "\n\n".join(f"## Parte {i}\n\n" + "palabra " * 300 for i in range(4))
        data, manifest = self.write_dataset({"a.md": long_page})
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        first = ingest(data_dir=data, manifest_path=manifest, **kwargs)
        (data / "a.md").write_text("## Parte 0\n\ncorto", encoding="utf-8")
        second = ingest(data_dir=data, manifest_path=manifest, **kwargs)
        self.assertGreater(first.chunks, 1)
        self.assertEqual(second.deleted, first.chunks - 1)
        self.assertEqual(list(pc.index.namespaces["ns"]), ["pydantic/a.md#0"])

    def test_vectors_of_someone_else_in_the_namespace_are_left_alone(self) -> None:
        pc = FakePinecone()
        foreign = {"id": "otro/doc#0", "values": [1.0] * DIMENSION, "metadata": {"text": "ajeno"}}
        pc.index.upsert(vectors=[foreign], namespace="ns")
        result = ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        self.assertEqual(result.deleted, 0)
        self.assertIn("otro/doc#0", pc.index.namespaces["ns"])
        loaded = {doc.id for doc in load_namespace_documents(pc.index, "ns")}
        self.assertNotIn("otro/doc#0", loaded)
        self.assertEqual(len(loaded), result.chunks)

    def test_embeddings_of_another_width_are_not_uploaded(self) -> None:
        pc = FakePinecone()
        with self.assertRaisesRegex(ValueError, "768 dimensiones"):
            ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(768), sleep=no_sleep)
        self.assertEqual(pc.index.namespaces, {})


class IngestedCase(unittest.TestCase):
    """The real dataset in a fake index, as python -m pinecone_rag.ingest would leave it."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pc = FakePinecone()
        cls.embeddings = KeywordEmbeddings()
        ingest(settings=SETTINGS, pc=cls.pc, embeddings=cls.embeddings, sleep=no_sleep)

    def system(self, **kwargs: Any) -> RAGSystem:
        vector = PineconeRetriever(index=self.pc.index, embeddings=self.embeddings, namespace="ns")
        return RAGSystem(vector, load_namespace_documents(self.pc.index, "ns"), **kwargs)


class RetrieverTests(IngestedCase):
    def test_vector_retriever_rebuilds_the_text_from_metadata(self) -> None:
        retriever = PineconeRetriever(index=self.pc.index, embeddings=self.embeddings, namespace="ns")
        docs = retriever.invoke("discriminated union")
        self.assertEqual(len(docs), 10)
        self.assertIn("union", docs[0].page_content.lower())
        scores = [doc.metadata["score"] for doc in docs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(docs[0].metadata[ID_KEY], docs[0].id)
        self.assertNotIn(TEXT_KEY, docs[0].metadata)

    def test_loads_the_whole_namespace_across_pages_and_fetch_batches(self) -> None:
        docs = load_namespace_documents(self.pc.index, "ns")
        self.assertEqual(len(docs), len(self.pc.index.namespaces["ns"]))
        self.assertTrue(all(size <= 100 for size in self.pc.index.fetch_sizes))

    def test_a_vector_without_text_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "x#0"):
            record_to_document("x#0", {"fuente": "x.md"})


class RAGSystemTests(IngestedCase):
    def test_returns_the_top_five_without_repeating_chunks(self) -> None:
        docs = self.system().search("¿Cómo funciona un field_validator con mode='before'?")
        ids = [doc.metadata[ID_KEY] for doc in docs]
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(docs[0].metadata["fuente"], "validators.md")

    def test_bm25_finds_an_exact_identifier(self) -> None:
        docs = self.system().search_bm25("AliasChoices")
        self.assertEqual(docs[0].metadata["fuente"], "alias.md")
        self.assertIn("AliasChoices", docs[0].page_content)

    def test_fusion_keeps_what_only_one_retriever_found(self) -> None:
        system = self.system()
        query = "AliasChoices strict"
        hybrid = {doc.metadata[ID_KEY] for doc in system.search(query)}
        lexical = {doc.metadata[ID_KEY] for doc in system.search_bm25(query)[:2]}
        semantic = {doc.metadata[ID_KEY] for doc in system.search_vector(query)[:2]}
        self.assertTrue(lexical & hybrid)
        self.assertTrue(semantic & hybrid)

    def test_async_search_matches_the_sync_one(self) -> None:
        system = self.system()
        query = "serialization alias"
        sync_ids = [doc.id for doc in system.search(query)]
        self.assertEqual([doc.id for doc in asyncio.run(system.asearch(query))], sync_ids)

    def test_empty_namespace_and_bad_queries(self) -> None:
        with self.assertRaisesRegex(ValueError, "ingest"):
            RAGSystem(PineconeRetriever(index=FakeIndex(), embeddings=self.embeddings, namespace="x"), [])
        for query, error in (("  ¿? ", ValueError), ("a" * 1001, ValueError), (None, TypeError)):
            with self.subTest(query=str(query)[:10]), self.assertRaises(error):
                clean_query(query)  # type: ignore[arg-type]


class MetricsTests(TempDirCase):
    def test_precision_and_recall_at_k(self) -> None:
        relevant = frozenset({"a.md"})
        retrieved = ["a.md", "b.md", "a.md", "c.md", "d.md", "a.md"]
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 0.4)
        self.assertEqual(recall_at_k(retrieved, relevant, 5), 1.0)
        self.assertEqual(recall_at_k(["b.md"] * 5 + ["a.md"], relevant, 5), 0.0)
        self.assertEqual(recall_at_k(["a.md"], frozenset({"a.md", "b.md"}), 5), 0.5)
        self.assertEqual(precision_at_k(["a.md"], relevant, 5), 0.2)

    def test_golden_set_has_five_questions_about_pages_of_the_dataset(self) -> None:
        items = load_golden_set()
        pages = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertTrue(item.esperados <= pages.keys(), item.esperados)

    def test_golden_set_validation(self) -> None:
        path = self.tmp / "golden.json"
        path.write_text(json.dumps([{"pregunta": "p", "documento_id_esperado": ["a.md", "b.md"]}]))
        self.assertEqual(load_golden_set(path)[0].esperados, {"a.md", "b.md"})
        for broken in ([], [{"pregunta": "p"}], [{"pregunta": " ", "documento_id_esperado": "a"}]):
            with self.subTest(broken=broken):
                path.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    load_golden_set(path)

    def test_report_averages_each_mode(self) -> None:
        items = [GoldenItem("uno", frozenset({"a.md"})), GoldenItem("dos", frozenset({"b.md"}))]
        doc = lambda source: SimpleNamespace(metadata={"fuente": source})  # noqa: E731
        report = evaluate("Fijo", lambda q: [doc("a.md")] * 5, items)
        self.assertEqual((report.precision, report.recall), (0.5, 0.5))
        text = format_report([report])
        self.assertIn("Fijo", text)
        self.assertIn("0.50", text)


if __name__ == "__main__":
    unittest.main()
