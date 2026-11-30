"""Casos límite del RAG con Pinecone: secciones, fusión híbrida, índice, ingesta y scripts.

Ningún test llama a una API ni lee .env: Pinecone y los embeddings son los falsos de
test_pinecone_rag.py. Donde importa cómo responde el SDK 10.3.0, el falso usa sus propias
piezas: el IndexModel que arma describe_index y la validación de cada vector antes del upsert.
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
    """El IndexModel que devuelve describe_index en el SDK 10.3.0 para ese schema."""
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
    """Un índice que ya existe, descrito con el IndexModel real del SDK."""

    def __init__(self, fields: dict[str, Any]) -> None:
        super().__init__(dimension=1536)
        self.fields = fields

    def describe_index(self, name: str) -> Any:
        return index_model(self.fields)


class SdkValidatingIndex(FakeIndex):
    """Valida cada lote como Index.upsert del SDK antes de mandarlo: un vector inválido
    hace fallar ese lote entero, pero los lotes anteriores ya quedaron subidos."""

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
    """Entiende la consulta en español como un modelo multilingüe: 'unión' es 'union'."""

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

    def test_fragmento_que_empieza_con_un_titulo_lleva_ese_titulo_como_seccion(self) -> None:
        wrong = {}
        for source in load_pages():
            # Solo títulos reales: un fragmento puede empezar con un "# comentario" de código.
            titles = {title for _, title in heading_positions(source.page_content)}
            for chunk in split_pages([source]):
                match = HEADING.match(chunk.page_content.split("\n", 1)[0])
                title = match.group(2).strip() if match else None
                if title in titles and chunk.metadata["seccion"] != title:
                    wrong[chunk.id] = (title, chunk.metadata["seccion"])
        self.assertEqual(wrong, {}, "fragmento: (título con el que empieza, seccion guardada)")

    def test_la_superposicion_entre_fragmentos_no_cambia_la_seccion(self) -> None:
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
            with self.subTest(chunk=chunk.id, empieza=content[:20]):
                self.assertEqual(chunk.metadata["seccion"], expected)


class HybridEdgeCaseTests(IngestedCase):
    def test_sin_coincidencias_lexicas_bm25_no_mete_fragmentos_al_azar(self) -> None:
        query = "¿Qué es una unión discriminada?"
        documents = load_namespace_documents(self.pc.index, "ns")
        vocabulary = {token for doc in documents for token in tokenize(doc.page_content)}
        self.assertFalse(set(tokenize(query)) & vocabulary, "la consulta no comparte palabras")
        vector = PineconeRetriever(
            index=self.pc.index, embeddings=TranslatingEmbeddings(), namespace="ns"
        )
        system = RAGSystem(vector, documents)
        semantic = {doc.metadata[ID_KEY] for doc in vector.invoke(query)}
        hybrid = [doc.metadata[ID_KEY] for doc in system.search(query)]
        self.assertEqual([id_ for id_ in hybrid if id_ not in semantic], [])


class SetupIndexEdgeCaseTests(unittest.TestCase):
    def test_indice_sin_un_unico_vector_denso_sale_con_mensaje_y_no_con_traceback(self) -> None:
        schemas = {
            "documentos": {"text": {"type": "string", "full_text_search": {}}},
            "dos densos": {**DENSE_1536, "otro": {**DENSE_1536["values"], "dimension": 768}},
        }
        for name, fields in schemas.items():
            with self.subTest(schema=name), mock.patch("logging.basicConfig"), mock.patch.object(
                pinecone_rag.setup_index, "settings_from_env", return_value=SETTINGS
            ), mock.patch.object(
                pinecone_rag.setup_index, "pinecone_client", return_value=SchemaPinecone(fields)
            ), self.assertRaises(SystemExit):
                pinecone_rag.setup_index.main()

    def test_si_otro_proceso_crea_el_indice_al_mismo_tiempo_se_reutiliza(self) -> None:
        class RacingPinecone(FakePinecone):
            def has_index(self, name: str) -> bool:
                return False

            def create_index(self, **kwargs: Any) -> None:
                self.dimension = 1536
                raise ConflictError(f"Resource {kwargs['name']} already exists")

        pc = RacingPinecone()
        self.assertFalse(ensure_index(pc, "docs", sleep=no_sleep))

    def test_un_indice_existente_con_la_forma_del_sdk_se_reutiliza(self) -> None:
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

    def test_archivo_con_tilde_no_deja_el_namespace_a_medias(self) -> None:
        accented = {"índice.md": "# Índice\n\nGuía de la documentación."}
        data, manifest = self.copy_dataset(accented)
        pc = FakePinecone()
        pc.index = SdkValidatingIndex()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        try:
            result = ingest(data_dir=data, manifest_path=manifest, **kwargs)
        except ValueError:
            uploaded = len(pc.index.namespaces.get("ns", {}))
            self.assertEqual(uploaded, 0, "fragmentos subidos antes de fallar")
        else:
            stored = pc.index.namespaces["ns"]
            self.assertEqual(len(stored), result.chunks)
            self.assertTrue(all(record_id.isascii() for record_id in stored))

    def test_indice_de_otra_dimension_no_gasta_embeddings_ni_sube_nada(self) -> None:
        pc = FakePinecone(dimension=768)
        embeddings = KeywordEmbeddings()
        with self.assertRaisesRegex(ValueError, "768"):
            ingest(settings=SETTINGS, pc=pc, embeddings=embeddings, sleep=no_sleep)
        self.assertEqual((embeddings.embedded, pc.index.namespaces), (0, {}))

    def test_reingesta_no_toca_otros_namespaces(self) -> None:
        pc = FakePinecone()
        other = {"id": "validators.md#0", "values": [1.0] * 1536, "metadata": {"text": "mío"}}
        pc.index.upsert(vectors=[other], namespace="otro-ns")
        ingest(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        self.assertEqual(pc.index.namespaces["otro-ns"], {"validators.md#0": other})

    def test_reingesta_sin_cambios_es_idempotente(self) -> None:
        pc = FakePinecone()
        kwargs = dict(settings=SETTINGS, pc=pc, embeddings=KeywordEmbeddings(), sleep=no_sleep)
        first = ingest(**kwargs)
        before = json.dumps(pc.index.namespaces, sort_keys=True)
        second = ingest(**kwargs)
        self.assertEqual((second.chunks, second.deleted), (first.chunks, 0))
        self.assertEqual(json.dumps(pc.index.namespaces, sort_keys=True), before)

    def test_si_falla_un_lote_no_se_borra_nada_de_lo_anterior(self) -> None:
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
    def test_clave_de_openai_rechazada_al_indexar_sale_con_mensaje(self) -> None:
        with mock.patch("logging.basicConfig"), mock.patch.object(
            pinecone_rag.ingest, "settings_from_env", return_value=SETTINGS
        ), mock.patch.object(
            pinecone_rag.ingest, "pinecone_client", return_value=FakePinecone()
        ), mock.patch.object(
            pinecone_rag.ingest, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), self.assertRaises(SystemExit):
            pinecone_rag.ingest.main()

    def test_clave_de_openai_rechazada_al_evaluar_sale_con_mensaje(self) -> None:
        with mock.patch("logging.basicConfig"), mock.patch.object(
            pinecone_rag.system, "settings_from_env", return_value=SETTINGS
        ), mock.patch.object(
            pinecone_rag.system, "pinecone_client", return_value=self.pc
        ), mock.patch.object(
            pinecone_rag.system, "embeddings_for", return_value=RejectedKeyEmbeddings()
        ), self.assertRaises(SystemExit):
            pinecone_rag.evaluate.main()


class GoldenSetEdgeCaseTests(TempDirCase):
    def test_formas_invalidas_se_rechazan_con_valueerror(self) -> None:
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
