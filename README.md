# Sistema RAG escalable con Pinecone

Pre-entrega 4 del curso AI Coder. Las entregas anteriores están en [ai-coder-house](https://github.com/madezdev/ai-coder-house).

Recuperación híbrida sobre un índice Serverless de Pinecone. Combina la búsqueda por similitud de vectores con BM25, que encuentra los términos exactos (`field_validator`, `AliasChoices`, `TypeAdapter`) que un embedding a veces diluye. El dataset son diez páginas de la documentación de Pydantic.

## Instalación

Se requiere Python 3.12, una clave de OpenAI y una cuenta de [Pinecone](https://app.pinecone.io) (alcanza el plan gratuito Starter).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Completa las claves en `.env`. El archivo está excluido de Git, y las credenciales se leen únicamente de ahí, no de variables del sistema.

| Variable | Descripción |
| --- | --- |
| `OPENAI_API_KEY` | Para los embeddings (`text-embedding-3-small`) |
| `PINECONE_API_KEY` | Se crea en [app.pinecone.io](https://app.pinecone.io), en API Keys |
| `INDEX_NAME` | Nombre del índice: minúsculas, números y guiones |
| `PINECONE_NAMESPACE` | Opcional; por defecto `pydantic-docs` |

## Replicar el índice

```bash
python -m pinecone_rag.setup_index   # crea el índice si no existe
python -m pinecone_rag.ingest        # parte la documentación y la sube al namespace
python -m pinecone_rag.evaluate      # Precision@5 y Recall@5 con el golden set
python -m pinecone_rag.system "¿Cómo valido una lista de enteros sin un BaseModel?"
```

`setup_index` crea el índice Serverless en AWS `us-east-1` (la única región del plan gratuito) con 1536 dimensiones, las de `text-embedding-3-small`, y métrica coseno, y espera a que esté listo. Si el índice ya existe, verifica que tenga esa dimensión y esa métrica, y si no frena con un error, en lugar de intentar subir vectores que Pinecone rechazaría. La ingesta hace el mismo chequeo antes de subir, así que también se puede correr directo. Indexar el dataset cuesta unos 48.000 tokens de embeddings, menos de un centavo de dólar.

## Qué pide la consigna y dónde está

| Consigna | Dónde |
| --- | --- |
| `.env` con `PINECONE_API_KEY`, `OPENAI_API_KEY` e `INDEX_NAME` | `pinecone_rag/settings.py`, `.env.example` |
| Script que verifica si el índice existe y lo crea en modo Serverless | `pinecone_rag/setup_index.py` |
| Ingesta con `RecursiveCharacterTextSplitter`, embeddings y metadatos (texto, fuente, página, categorías) en un namespace | `pinecone_rag/ingest.py` |
| Clase `RAGSystem` con un `EnsembleRetriever` de BM25 y Pinecone que devuelve el top-5 | `pinecone_rag/system.py` |
| `evaluate.py` con 5 preguntas, Precision@5, Recall@5 y un resumen en consola | `pinecone_rag/evaluate.py`, `pinecone_rag/golden_set.json` |

## Estructura

```text
pinecone_rag/
├── settings.py         # Lectura del .env, forma del índice, namespace y chunking
├── setup_index.py      # Crea el índice Serverless si no existe y valida el que ya está
├── ingest.py           # Ingesta: chunking, embeddings y carga en Pinecone con metadatos
├── retrievers.py       # Búsqueda vectorial en Pinecone y lectura de los fragmentos guardados
├── system.py           # RAGSystem: BM25 + vectores con EnsembleRetriever
├── evaluate.py         # Precision@5 y Recall@5 sobre el golden set
└── golden_set.json     # Cinco preguntas con su documento esperado
data_pydantic/          # Dataset: diez páginas de la documentación de Pydantic
tests/                  # Pruebas unitarias
```

## Dataset

Diez páginas de la sección Concepts de la documentación de Pydantic 2.14.3: alias, configuración, dataclasses, campos, JSON Schema, serialización, modo estricto, `TypeAdapter`, uniones y validadores. Están en `data_pydantic/` tal como vienen en el repositorio de Pydantic, que las publica con licencia MIT (`data_pydantic/LICENSE-pydantic`). `data_pydantic/manifest.json` le asigna a cada archivo su título, la URL de su página en la documentación y sus categorías.

## Ingesta

- **Chunking**: `RecursiveCharacterTextSplitter` cuenta tokens de `cl100k_base`, la codificación de los embeddings de OpenAI, con fragmentos de 600 tokens y 80 de overlap. Corta primero en los títulos de Markdown y después en párrafos, líneas y palabras. Se descartan los fragmentos sin texto, como un cierre de bloque de código suelto.
- **Metadatos**: cada vector lleva el texto del fragmento, así una consulta no necesita otra base para mostrar el resultado.

| Campo | Ejemplo |
| --- | --- |
| `text` | El texto del fragmento |
| `fuente` | `validators.md`, el id del documento que usa la evaluación |
| `titulo` | `Validators` |
| `pagina` | `https://pydantic.dev/docs/validation/latest/concepts/validators/`: cada archivo es una página de la documentación |
| `categorias` | `["validacion"]` |
| `seccion` | `Field validators`, el título bajo el que cae el fragmento |
| `fragmento` | Número de fragmento dentro del archivo |

- **Carga**: los ids son `pydantic/archivo#n` (por ejemplo `pydantic/validators.md#3`), así que volver a correr la ingesta reemplaza los mismos vectores. Se suben en lotes de 100 al namespace (`pydantic-docs` por defecto) y después se borran los ids con ese prefijo que ya no existen, por ejemplo si una página quedó más corta. El prefijo evita borrar o leer vectores que otro proyecto haya guardado en el mismo namespace; aun así, lo más prolijo es usar un índice o un namespace solo para esto. Como Pinecone tarda unos segundos en reflejar las escrituras, el script espera a que el namespace muestre todos los vectores.

## Recuperador híbrido

```text
RAGSystem.search(pregunta)
  -> LexicalRetriever       hasta 10 candidatos por coincidencia de palabras (BM25)
  -> PineconeRetriever      10 candidatos por similitud de coseno con text-embedding-3-small
  -> EnsembleRetriever      Reciprocal Rank Fusion, pesos 0.5 y 0.5, sin repetir fragmentos
  -> top-5
```

- **Vectorial**: `PineconeRetriever` es un `BaseRetriever` de LangChain sobre el SDK nativo de Pinecone. No se usa `PineconeVectorStore` porque `langchain-pinecone` todavía exige `pinecone<8` y el SDK ya va por la 10. La pregunta se convierte en embedding con el mismo modelo con el que se indexó.
- **Léxico**: `LexicalRetriever` es un `BM25Retriever` que descarta los fragmentos sin ninguna palabra de la pregunta: el original siempre devuelve 10, aunque tengan puntaje 0, y en la fusión esos fragmentos al azar desplazarían a los de la búsqueda vectorial. Se arma al crear el `RAGSystem` con los textos guardados en Pinecone (`list` + `fetch` del namespace), así los dos recuperadores ven exactamente los mismos fragmentos. El tokenizador pasa a minúsculas y separa por `\w+`, para que `field_validator` quede como una sola palabra.
- **Fusión**: `EnsembleRetriever` suma `peso / (posición + 60)` por cada lista donde aparece un fragmento y deduplica por id. Cada recuperador propone 10 candidatos para que un fragmento que solo uno de los dos pone arriba pueda entrar en el top-5.

```python
from pinecone_rag import RAGSystem

system = RAGSystem.from_env()
for doc in system.search("¿Qué es una unión discriminada?"):
    print(doc.metadata["chunk_id"], doc.metadata["seccion"])
```

`search_bm25` y `search_vector` devuelven el top-5 de cada recuperador por separado, y `asearch` es la versión asíncrona de `search`.

## Evaluación

`pinecone_rag/golden_set.json` tiene cinco preguntas con el documento que las responde (`{"pregunta": ..., "documento_id_esperado": "validators.md"}`). Dos nombran identificadores de Pydantic (`field_validator`, `BaseModel`) y tres están escritas sin ellos, para medir los dos recuperadores. `evaluate.py` corre cada pregunta con BM25 solo, con la búsqueda vectorial sola y con el híbrido, y para cada una calcula:

- **Recall@5**: si el documento esperado aparece entre los 5 fragmentos recuperados (1 o 0).
- **Precision@5**: qué parte de los 5 fragmentos viene del documento esperado.

## Limitaciones conocidas

- BM25 vive en memoria: `RAGSystem.from_env()` lee todos los fragmentos del namespace al arrancar. Con este dataset son unos segundos; con millones de fragmentos habría que pasar a los vectores sparse de Pinecone para que la parte léxica también se resuelva en el índice.
- Las preguntas están en español y la documentación en inglés. BM25 solo acierta con identificadores y palabras compartidas; la búsqueda vectorial cubre el cambio de idioma.
- Cinco preguntas son pocas para sacar conclusiones, y los pesos 0.5/0.5 no se ajustaron: ajustarlos con estas mismas cinco preguntas sería sobreajustar.
- Precision@5 solo cuenta como útiles los fragmentos del documento esperado; un fragmento de otra página que también sirve cuenta como no relevante.
- Volver a correr la ingesta recalcula todos los embeddings, aunque los archivos no hayan cambiado.

## Pruebas

```bash
python -m unittest discover -s tests -v
```

No llaman a ninguna API ni consumen créditos: usan un Pinecone y unos embeddings en memoria. La primera corrida necesita red, porque `tiktoken` descarga la codificación `cl100k_base` y la deja en caché.

`tests/test_pinecone_rag.py` cubre la lectura del `.env`, la creación y validación del índice, el chunking del dataset, la carga por lotes con metadatos, el borrado de fragmentos viejos, la recuperación vectorial, BM25 y la fusión, y las métricas. `tests/test_pinecone_rag_edge_cases.py` suma casos límite: la sección de los fragmentos que empiezan con la cola de la anterior, preguntas sin palabras en común con el corpus, nombres de archivo con tildes, un índice que otro proceso crea al mismo tiempo o que no tiene un único vector denso, una falla a mitad de la carga y claves de OpenAI rechazadas.
