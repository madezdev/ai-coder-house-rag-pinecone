"""Creates the serverless index when it is missing and checks that an existing one fits.

``python -m pinecone_rag.setup_index``
"""

import logging
import time
from collections.abc import Callable
from typing import Any

from pinecone import ConflictError, Pinecone, ServerlessSpec
from pinecone.exceptions import PineconeException

from .settings import (
    CLOUD,
    DIMENSION,
    EMBEDDING_MODEL,
    METRIC,
    REGION,
    pinecone_client,
    settings_from_env,
)

logger = logging.getLogger(__name__)

READY_TIMEOUT_S = 180.0
POLL_INTERVAL_S = 3.0


def ensure_index(
    pc: Pinecone,
    name: str,
    *,
    timeout_s: float = READY_TIMEOUT_S,
    poll_s: float = POLL_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Make sure ``name`` exists, fits the embeddings and is ready. True if it was created."""
    if pc.has_index(name):
        check_index(pc.describe_index(name))
        created = False
    else:
        logger.info("Creando el índice %s (serverless, %s %s)", name, CLOUD, REGION)
        try:
            pc.create_index(
                name=name,
                dimension=DIMENSION,
                metric=METRIC,
                spec=ServerlessSpec(cloud=CLOUD, region=REGION),
                timeout=-1,
            )
            created = True
        except ConflictError:
            # Another process created it between has_index and create_index.
            check_index(pc.describe_index(name))
            created = False
    wait_until_ready(pc, name, timeout_s=timeout_s, poll_s=poll_s, sleep=sleep)
    return created


def check_index(description: Any) -> None:
    """Vectors of another width cannot be stored, and another metric changes the ranking."""
    try:
        dimension = description.dimension
    except AttributeError as exc:
        # The SDK raises when the index has no single dense vector field.
        raise ValueError(
            f"El índice {description.name} no guarda un único vector denso: usa otro INDEX_NAME"
        ) from exc
    if dimension != DIMENSION:
        raise ValueError(
            f"El índice {description.name} tiene dimensión {dimension} y "
            f"{EMBEDDING_MODEL} genera {DIMENSION}: usa otro INDEX_NAME o borra ese índice"
        )
    if description.metric != METRIC:
        raise ValueError(
            f"El índice {description.name} usa la métrica {description.metric} y no {METRIC}"
        )


def wait_until_ready(
    pc: Pinecone,
    name: str,
    *,
    timeout_s: float,
    poll_s: float,
    sleep: Callable[[float], None],
) -> None:
    waited = 0.0
    while not (status := pc.describe_index(name).status).ready:
        if status.state == "InitializationFailed":
            raise ValueError(f"Pinecone no pudo inicializar el índice {name}")
        if waited >= timeout_s:
            raise TimeoutError(f"El índice {name} no quedó listo en {timeout_s:.0f} s")
        sleep(poll_s)
        waited += poll_s


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    try:
        settings = settings_from_env()
        pc = pinecone_client(settings)
        created = ensure_index(pc, settings.index_name)
        description = pc.describe_index(settings.index_name)
    except (ValueError, TimeoutError, PineconeException) as exc:
        raise SystemExit(f"No se pudo preparar el índice: {exc}") from exc
    state = "creado" if created else "ya existía"
    print(
        f"Índice {description.name} {state}: {description.dimension} dimensiones, "
        f"métrica {description.metric}, listo"
    )


if __name__ == "__main__":
    main()
