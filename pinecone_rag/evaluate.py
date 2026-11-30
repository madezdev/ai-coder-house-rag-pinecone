"""Precision@k and Recall@k of BM25, vector search and the hybrid on a small golden set.

``python -m pinecone_rag.evaluate``
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from openai import OpenAIError
from pinecone.exceptions import PineconeException

from .settings import GOLDEN_SET_PATH, TOP_K
from .system import RAGSystem, clean_query

Search = Callable[[str], list[Document]]


@dataclass(frozen=True)
class GoldenItem:
    pregunta: str
    esperados: frozenset[str]


@dataclass(frozen=True)
class QuestionResult:
    item: GoldenItem
    recuperados: list[str]
    precision: float
    recall: float


@dataclass(frozen=True)
class ModeReport:
    modo: str
    resultados: list[QuestionResult]

    @property
    def precision(self) -> float:
        return mean(result.precision for result in self.resultados)

    @property
    def recall(self) -> float:
        return mean(result.recall for result in self.resultados)


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[GoldenItem]:
    """Pairs {"pregunta", "documento_id_esperado"}; the expected id may also be a list."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path.name} tiene que ser una lista con al menos una pregunta")
    items = []
    for position, entry in enumerate(raw, start=1):
        question = entry.get("pregunta") if isinstance(entry, dict) else None
        expected = entry.get("documento_id_esperado") if isinstance(entry, dict) else None
        if isinstance(expected, str):
            expected = [expected]
        valid = (
            isinstance(question, str)
            and isinstance(expected, list)
            and expected
            and all(isinstance(doc, str) and doc for doc in expected)
        )
        if not valid:
            raise ValueError(f"{path.name}: la entrada {position} necesita pregunta y documento")
        try:
            # The same check the search applies, so a bad question fails before any query.
            question = clean_query(question)
        except ValueError as exc:
            raise ValueError(f"{path.name}: la entrada {position}: {exc}") from exc
        items.append(GoldenItem(pregunta=question, esperados=frozenset(expected)))
    return items


def precision_at_k(retrieved: list[str], relevant: frozenset[str], k: int) -> float:
    """Share of the k slots filled by a chunk of a relevant document."""
    return sum(doc in relevant for doc in retrieved[:k]) / k


def recall_at_k(retrieved: list[str], relevant: frozenset[str], k: int) -> float:
    """Share of the relevant documents that appear among the first k chunks."""
    return len(relevant & set(retrieved[:k])) / len(relevant)


def evaluate(modo: str, search: Search, items: list[GoldenItem], k: int = TOP_K) -> ModeReport:
    results = []
    for item in items:
        retrieved = [doc.metadata["fuente"] for doc in search(item.pregunta)]
        results.append(
            QuestionResult(
                item=item,
                recuperados=retrieved,
                precision=precision_at_k(retrieved, item.esperados, k),
                recall=recall_at_k(retrieved, item.esperados, k),
            )
        )
    return ModeReport(modo=modo, resultados=results)


def format_report(reports: list[ModeReport], k: int = TOP_K) -> str:
    lines = [f"Evaluación con {len(reports[0].resultados)} preguntas, top-{k}", ""]
    for number, result in enumerate(reports[-1].resultados, start=1):
        lines.append(f"{number}. {result.item.pregunta}")
        lines.append(f"   esperado: {', '.join(sorted(result.item.esperados))}")
        for report in reports:
            current = report.resultados[number - 1]
            lines.append(
                f"   {report.modo:<10} P@{k}={current.precision:.2f} R@{k}={current.recall:.2f}  "
                f"{' '.join(current.recuperados)}"
            )
    lines += ["", f"{'Modo':<10} {'Precision@' + str(k):>12} {'Recall@' + str(k):>9}"]
    for report in reports:
        lines.append(f"{report.modo:<10} {report.precision:>12.2f} {report.recall:>9.2f}")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    try:
        items = load_golden_set()
        system = RAGSystem.from_env()
        reports = [
            evaluate("BM25", system.search_bm25, items),
            evaluate("Vectorial", system.search_vector, items),
            evaluate("Híbrido", system.search, items),
        ]
    except (OSError, ValueError, TypeError, PineconeException, OpenAIError) as exc:
        raise SystemExit(f"No se pudo evaluar: {exc}") from exc
    print(format_report(reports))


if __name__ == "__main__":
    main()
