"""DB2 vector store wrapper."""

from __future__ import annotations

import enum
import functools
import hashlib
import json
import logging
import os
import re
import uuid
from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
    cast,
)

import ibm_db_dbi  # type: ignore[import-untyped]
import numpy as np
from langchain_community.vectorstores.utils import maximal_marginal_relevance
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from typing_extensions import override

from langchain_db2.utils import EmbeddingsSchema

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ibm_db_dbi import Connection
    from langchain_core.embeddings import Embeddings


class Db2DistanceStrategy(enum.StrEnum):
    """Distance metrics supported by the Db2 ``VECTOR_DISTANCE`` function.

    All metrics can be used for similarity search. Only ``EUCLIDEAN_DISTANCE``,
    ``EUCLIDEAN_SQUARED`` and ``COSINE`` can also be used with
    ``DB2VS.create_index()`` (Db2 12.1.5 or later).
    """

    EUCLIDEAN_DISTANCE = "EUCLIDEAN_DISTANCE"
    EUCLIDEAN_SQUARED = "EUCLIDEAN_SQUARED"
    COSINE = "COSINE"
    DOT_PRODUCT = "DOT_PRODUCT"
    HAMMING = "HAMMING"
    MANHATTAN = "MANHATTAN"


_INDEXABLE_STRATEGIES = (
    Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
    Db2DistanceStrategy.EUCLIDEAN_SQUARED,
    Db2DistanceStrategy.COSINE,
)

# One part of a (possibly schema-qualified) name: delimited or ordinary.
_IDENTIFIER_PART = re.compile(r'\s*(?:"((?:[^"]|"")+)"|((?:[^\W\d]|[@#$])[\w@#$]*))\s*')


logger = logging.getLogger(__name__)
log_level = os.getenv("LOG_LEVEL", "ERROR").upper()
logging.basicConfig(
    level=getattr(logging, log_level),
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# Define a type variable that can be any kind of function
T = TypeVar("T", bound=Callable[..., Any])


def _handle_exceptions(func: T) -> T:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        try:
            return func(*args, **kwargs)
        except RuntimeError as db_err:
            # Handle a known type of error (e.g., DB-related) specifically
            exception_msg = "DB-related error occurred."
            logger.exception(exception_msg)
            error_msg = f"Failed due to a DB issue: {db_err}"
            raise RuntimeError(error_msg) from db_err
        except ValueError as val_err:
            # Handle another known type of error specifically
            exception_msg = "Validation error."
            logger.exception(exception_msg)
            error_msg = f"Validation failed: {val_err}"
            raise ValueError(error_msg) from val_err
        except Exception as e:
            # Generic handler for all other exceptions
            exception_msg = f"An unexpected error occurred: {e}"
            logger.exception(exception_msg)
            error_msg = f"Unexpected error: {e}"
            raise RuntimeError(error_msg) from e

    return cast("T", wrapper)


def _table_exists(client: Connection, table_name: str) -> bool:
    cursor = client.cursor()
    try:
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")  # noqa: S608
    except Exception as ex:
        if "SQL0204N" in str(ex):
            return False
        raise
    finally:
        cursor.close()
    return True


def _to_distance_strategy(value: str | enum.Enum) -> Db2DistanceStrategy:
    """Convert a strategy name or enum member to ``Db2DistanceStrategy``.

    Accepting any enum with a matching value keeps code that passes the
    ``DistanceStrategy`` enum from ``langchain-community`` working.
    """
    name = value.value if isinstance(value, enum.Enum) else value
    try:
        return Db2DistanceStrategy(name)
    except ValueError as ex:
        supported = ", ".join(strategy.value for strategy in Db2DistanceStrategy)
        error_msg = f"Unsupported distance strategy: {value}. Use one of: {supported}."
        raise ValueError(error_msg) from ex


def _get_distance_function(distance_strategy: Db2DistanceStrategy) -> str:
    """Return the Db2 ``VECTOR_DISTANCE`` keyword for a distance strategy."""
    distance_strategy2function = {
        Db2DistanceStrategy.EUCLIDEAN_DISTANCE: "EUCLIDEAN",
        Db2DistanceStrategy.EUCLIDEAN_SQUARED: "EUCLIDEAN_SQUARED",
        Db2DistanceStrategy.COSINE: "COSINE",
        Db2DistanceStrategy.DOT_PRODUCT: "DOT",
        Db2DistanceStrategy.HAMMING: "HAMMING",
        Db2DistanceStrategy.MANHATTAN: "MANHATTAN",
    }

    if distance_strategy in distance_strategy2function:
        return distance_strategy2function[distance_strategy]

    error_msg = f"Unsupported distance strategy: {distance_strategy}"
    raise ValueError(error_msg)


def _parse_name(name: str) -> tuple[str | None, str]:
    """Split ``[schema.]object`` into the names as the Db2 catalog stores them.

    Follows Db2 identifier rules: ordinary identifiers fold to upper case and
    delimited (double-quoted) identifiers keep their exact spelling.

    Raises:
        ValueError: If ``name`` is not a valid one or two part identifier.
    """
    parts: list[str] = []
    position = 0
    while found := _IDENTIFIER_PART.match(name, position):
        delimited, ordinary = found.groups()
        parts.append(delimited.replace('""', '"') if delimited else ordinary.upper())
        position = found.end()
        if position == len(name):
            match parts:
                case [object_name]:
                    return None, object_name
                case [schema, object_name]:
                    return schema, object_name
        if not name.startswith(".", position):
            break
        position += 1

    error_msg = f"Invalid Db2 identifier: {name!r}"
    raise ValueError(error_msg)


def _quote_ident(name: str) -> str:
    """Delimit a catalog name so it can be placed safely in a SQL statement."""
    return '"' + name.replace('"', '""') + '"'


def _quote_name(schema: str | None, name: str) -> str:
    quoted = _quote_ident(name)
    return f"{_quote_ident(schema)}.{quoted}" if schema else quoted


def _current_schema(client: Connection) -> str:
    cursor = client.cursor()
    try:
        cursor.execute("VALUES CURRENT SCHEMA")
        return str(cursor.fetchone()[0]).rstrip()
    finally:
        cursor.close()


@_handle_exceptions
def _create_table(
    client: Connection,
    table_name: str,
    embedding_dim: int,
    text_field: str = "text",
    tablespace: str | None = None,
) -> None:
    cols_dict = {
        "id": "CHAR(16) PRIMARY KEY NOT NULL",
        text_field: "CLOB",
        "metadata": "BLOB",
        "embedding": f"vector({embedding_dim}, FLOAT32)",
    }

    if not _table_exists(client, table_name):
        cursor = client.cursor()
        ddl_body = ", ".join(
            f"{col_name} {col_type}" for col_name, col_type in cols_dict.items()
        )
        ddl = f"CREATE TABLE {table_name} ({ddl_body})"
        if tablespace:
            schema, name = _parse_name(tablespace)
            ddl += f" IN {_quote_name(schema, name)}"
        try:
            cursor.execute(ddl)
            cursor.execute("COMMIT")
            info_msg = f"Table {table_name} created successfully..."
            logger.info(info_msg)
        finally:
            cursor.close()
    else:
        info_msg = f"Table {table_name} already exists..."
        logger.info(info_msg)


@_handle_exceptions
def drop_table(client: Connection, table_name: str) -> None:
    """Drop a table from the database.

    Args:
        client: The `ibm_db_dbi` connection object
        table_name: The name of the table to drop

    Raises:
        RuntimeError: If an error occurs while dropping the table

    ??? example "Example"

        ```python
        from langchain_db2.db2vs import drop_table

        drop_table(
            client=db_client,  # ibm_db_dbi.Connection
            table_name="TABLE_NAME",
        )
        ```

    """
    if _table_exists(client, table_name):
        cursor = client.cursor()
        ddl = f"DROP TABLE {table_name}"
        try:
            cursor.execute(ddl)
            cursor.execute("COMMIT")
            info_msg = f"Table {table_name} dropped successfully..."
            logger.info(info_msg)
        finally:
            cursor.close()
    else:
        info_msg = f"Table {table_name} not found..."
        logger.info(info_msg)


@_handle_exceptions
def drop_index(client: Connection, index_name: str) -> None:
    """Drop an index from the database if it exists.

    Args:
        client: The `ibm_db_dbi` connection object
        index_name: Name of the index, optionally schema-qualified. Unquoted
            names are case-insensitive.

    Raises:
        ValueError: If ``index_name`` is not a valid Db2 identifier
        RuntimeError: If an error occurs while dropping the index

    ??? example "Example"

        ```python
        from langchain_db2 import drop_index

        drop_index(
            client=db_client,  # ibm_db_dbi.Connection
            index_name="VIDX1",
        )
        ```

    """
    ddl = f"DROP INDEX {_quote_name(*_parse_name(index_name))}"
    cursor = client.cursor()
    try:
        cursor.execute(ddl)
        client.commit()
        logger.info("Index %s dropped.", index_name)
    except Exception as ex:
        if "SQL0204N" not in str(ex):
            raise
        logger.info("Index %s not found, nothing to drop.", index_name)
    finally:
        cursor.close()


@_handle_exceptions
def clear_table(client: Connection, table_name: str) -> None:
    """Remove all records from the table using TRUNCATE.

    Args:
        client: The ibm_db_dbi connection object
        table_name: The name of the table to clear

    ??? example "Example"

        ```python
        from langchain_db2.db2vs import clear_table

        clear_table(
            client=db_client,  # ibm_db_dbi.Connection
            table_name="TABLE_NAME",
        )
        ```
    """
    if not _table_exists(client, table_name):
        info_msg = f"Table {table_name} not found…"
        logger.info(info_msg)
        return

    cursor = client.cursor()
    ddl = f"TRUNCATE TABLE {table_name} IMMEDIATE"
    try:
        client.commit()
        cursor.execute(ddl)
        client.commit()
        info_msg = f"Table {table_name} cleared successfully."
        logger.info(info_msg)
    except Exception:
        client.rollback()
        exception_msg = f"Failed to clear table {table_name}. Rolled back."
        logger.exception(exception_msg)
        raise
    finally:
        cursor.close()


class DB2VS(VectorStore):
    """`DB2VS` vector store.

    Args:
        embedding_function: The embedding backend used to generate vectors for stored
            texts and queries
        table_name: DB2 table name
        client: Existing DB2 connection. Required if `connection_args` is not provided
        distance_strategy: Similarity metric used by Db2 `VECTOR_DISTANCE` when
            ranking results. A `Db2DistanceStrategy`, its name, or the equivalent
            `langchain-community` `DistanceStrategy` member
        query: Probe text used once to infer embedding dimension
        params: Extra options
        connection_args: Connection parameters used when `client` is not supplied.
            Expected keys: `{"database": str, "host": str, "port": str,
            "username": str, "password": str, "security": bool}`
        text_field: Column name for the raw text (CLOB)
        approximate_search: Run similarity and MMR searches with
            `FETCH APPROX FIRST` so that Db2 can use a vector index created by
            `create_index()`. Requires Db2 12.1.5 or later. Results are
            approximate. By default the search syntax is unchanged
        tablespace: Tablespace for the table, if this store has to create it.
            Db2 uses its default tablespace when omitted. A vector index needs a
            large page size for high-dimensional embeddings, see `create_index()`

    ???+ info "Setup"

        To use, you should have:

        - the `langchain_db2` python package installed
        - a connection to db2 database with vector store feature (v12.1.2+)

        ```bash
        pip install -U langchain-db2

        # or using uv
        uv add langchain-db2
        ```

    ??? info "Instantiate"

        Create a Vector Store instance with `ibm_db_dbi.Connection` object

        ```python
        from langchain_db2 import DB2VS

        db2vs = DB2VS(
            embedding_function=embeddings, table_name=table_name, client=db_client
        )
        ```

        Create a Vector Store instance with `connection_args`

        ```python
        from langchain_db2 import DB2VS

        db2vs = DB2VS(
            embedding_function=embeddings,
            table_name=table_name,
            connection_args={
                "database": "<DATABASE>",
                "host": "<HOST>",
                "port": "<PORT>",
                "username": "<USERNAME>",
                "password": "<PASSWORD>",
                "security": False,
            },
        )
        ```

    """

    def __init__(
        self,
        embedding_function: Callable[[str], list[float]] | Embeddings,
        table_name: str,
        client: Connection | None = None,
        distance_strategy: Db2DistanceStrategy
        | str
        | enum.Enum = Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        query: str | None = "What is a Db2 database",
        params: dict[str, Any] | None = None,
        connection_args: dict[str, Any] | None = None,
        text_field: str = "text",
        *,
        approximate_search: bool = False,
        tablespace: str | None = None,
    ):
        """`DB2VS` vector store."""
        # Validate before connecting or creating anything.
        self.distance_strategy = _to_distance_strategy(distance_strategy)
        self.approximate_search = approximate_search

        if client is None:
            if connection_args is not None:
                database = connection_args.get("database")
                host = connection_args.get("host")
                port = connection_args.get("port")
                username = connection_args.get("username")
                password = connection_args.get("password")

                conn_str = (
                    f"DATABASE={database};hostname={host};port={port};"
                    f"uid={username};pwd={password};"
                )

                if "security" in connection_args:
                    security = connection_args.get("security")
                    conn_str += f"security={security};"

                self.client = ibm_db_dbi.connect(conn_str, "", "")
            else:
                error_msg = "No valid connection or connection_args is passed"
                raise ValueError(error_msg)
        else:
            """Initialize with ibm_db_dbi client."""
            self.client = client
        try:
            """Initialize with necessary components."""
            if not isinstance(embedding_function, EmbeddingsSchema):
                logger.warning(
                    "`embedding_function` is expected to be an Embeddings "
                    "object, support for passing in a function will soon "
                    "be removed.",
                )
            self.embedding_function = embedding_function
            self.query = query
            embedding_dim = self.get_embedding_dimension()

            self.table_name = table_name
            self.params = params
            self._text_field = text_field
            _create_table(
                self.client,
                self.table_name,
                embedding_dim,
                text_field=self._text_field,
                tablespace=tablespace,
            )
        except ibm_db_dbi.DatabaseError as db_err:
            exception_msg = f"Database error occurred while create table: {db_err}"
            logger.exception(exception_msg)
            error_msg = "Failed to create table due to a database error."
            raise RuntimeError(error_msg) from db_err
        except ValueError as val_err:
            exception_msg = f"Validation error: {val_err}"
            logger.exception(exception_msg)
            error_msg = "Failed to create table due to a validation error."
            raise RuntimeError(error_msg) from val_err
        except Exception as ex:
            exception_msg = "An unexpected error occurred while creating the table."
            logger.exception(exception_msg)
            error_msg = "Failed to create table due to an unexpected error."
            raise RuntimeError(error_msg) from ex

    @property
    def embeddings(self) -> Embeddings | None:
        """A property that returns an Embeddings instance.

        Returns:
            Embeddings instance if embedding_function is an instance of
                Embeddings, otherwise returns None
        """
        return (
            self.embedding_function
            if isinstance(self.embedding_function, EmbeddingsSchema)
            else None
        )

    def get_embedding_dimension(self) -> int:
        """Embed the single document by wrapping it in a list."""
        embedded_document = self._embed_documents(
            [self.query if self.query is not None else ""],
        )

        # Get the first (and only) embedding's dimension
        return len(embedded_document[0])

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        if isinstance(self.embedding_function, EmbeddingsSchema):
            return self.embedding_function.embed_documents(texts)
        if callable(self.embedding_function):
            return [self.embedding_function(text) for text in texts]
        error_msg = "The embedding_function is neither Embeddings nor callable."  # type: ignore[unreachable]
        raise TypeError(error_msg)

    def _embed_query(self, text: str) -> list[float]:
        if isinstance(self.embedding_function, EmbeddingsSchema):
            return self.embedding_function.embed_query(text)
        return self.embedding_function(text)

    def _fetch_clauses(self, k: int) -> tuple[str, str]:
        """Return the ``WHERE`` and ``FETCH`` clauses of a top-k search."""
        if not self.approximate_search:
            return "", f"FETCH FIRST {k} ROWS ONLY"
        # Db2 skips a vector index on a nullable column unless NULLs are
        # explicitly excluded.
        return "WHERE embedding IS NOT NULL", f"FETCH APPROX FIRST {k} ROWS ONLY"

    @_handle_exceptions
    @override
    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[Any, Any]] | None = None,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Add more texts to the vectorstore.

        Args:
            texts: Iterable of strings to add to the vectorstore
            metadatas: Optional list of metadatas associated with the texts
            ids: Optional list of ids for the texts that are being added to
                the vector store
            kwargs: vectorstore specific parameters

        Returns:
            List of ids from adding the texts into the vectorstore
        """
        texts = list(texts)

        if metadatas and len(metadatas) != len(texts):
            msg = (
                f"metadatas must be the same length as texts. "
                f"Got {len(metadatas)} metadatas and {len(texts)} texts."
            )
            raise ValueError(msg)

        if ids:
            if len(ids) != len(texts):
                msg = (
                    f"ids must be the same length as texts. "
                    f"Got {len(ids)} ids and {len(texts)} texts."
                )
                raise ValueError(msg)
            # If ids are provided, hash them to maintain consistency
            processed_ids = [
                hashlib.sha256(_id.encode()).hexdigest()[:16].upper() for _id in ids
            ]
        elif metadatas:
            if all("id" in metadata for metadata in metadatas):
                # If no ids are provided but metadatas with ids are, generate
                # ids from metadatas
                processed_ids = [
                    hashlib.sha256(metadata["id"].encode()).hexdigest()[:16].upper()
                    for metadata in metadatas
                ]
            else:
                # In the case partial metadata has id, generate new id if metadate
                # doesn't have it.
                processed_ids = []
                for metadata in metadatas:
                    if "id" in metadata:
                        processed_ids.append(
                            hashlib.sha256(metadata["id"].encode())
                            .hexdigest()[:16]
                            .upper(),
                        )
                    else:
                        processed_ids.append(
                            hashlib.sha256(str(uuid.uuid4()).encode())
                            .hexdigest()[:16]
                            .upper(),
                        )
        else:
            # Generate new ids if none are provided
            generated_ids = [
                str(uuid.uuid4()) for _ in texts
            ]  # uuid4 is more standard for random UUIDs
            processed_ids = [
                hashlib.sha256(_id.encode()).hexdigest()[:16].upper()
                for _id in generated_ids
            ]

        embeddings = self._embed_documents(texts)
        if not metadatas:
            metadatas = [{} for _ in texts]

        embedding_len = self.get_embedding_dimension()
        docs: list[tuple[Any, Any, Any, Any]]
        docs = [
            (id_, f"{embedding}", json.dumps(metadata), text)
            for id_, embedding, metadata, text in zip(
                processed_ids,
                embeddings,
                metadatas,
                texts,
                strict=False,
            )
        ]

        sql_insert = (
            f"INSERT INTO "  # noqa: S608
            f"{self.table_name} (id, embedding, metadata, {self._text_field}) "
            f"VALUES (?, VECTOR(cast(? as CLOB(100000)), {embedding_len}, FLOAT32), "
            f"SYSTOOLS.JSON2BSON(?), ?)"
        )

        cursor = self.client.cursor()
        try:
            cursor.executemany(sql_insert, docs)
            cursor.execute("COMMIT")
        finally:
            cursor.close()
        return processed_ids

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,  # noqa: A002
        **kwargs: Any,
    ) -> list[Document]:
        """Return docs most similar to query.

        Args:
            query: The natural-language text to search for
            k: Number of Documents to return
            filter: Filter by metadata
            kwargs: Additional keyword args

        Returns:
            Documents most similar to a query
        """
        if isinstance(self.embedding_function, EmbeddingsSchema):
            embedding = self.embedding_function.embed_query(query)
        return self.similarity_search_by_vector(
            embedding=embedding,
            k=k,
            filter=filter,
            **kwargs,
        )

    def similarity_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        filter: dict[str, Any] | None = None,  # noqa: A002
        **kwargs: Any,
    ) -> list[Document]:
        """Return documents most similar to a query embedding.

        Args:
            embedding: Embedding to look up documents similar to
            k: Number of Documents to return
            filter: Filter by metadata
            kwargs: Additional keyword args

        Returns:
            Documents ordered from most to least similar
        """
        docs_and_scores = self.similarity_search_by_vector_with_relevance_scores(
            embedding=embedding,
            k=k,
            filter=filter,
            **kwargs,
        )
        return [doc for doc, _ in docs_and_scores]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,  # noqa: A002
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """Return the top-k documents most similar to a text query, with scores.

        Args:
            query: Natural-language query to embed and search with
            k: Number of results to return
            filter: Filter by metadata
            kwargs: Additional keyword args

        Returns:
            A list of (document, score) pairs ordered by similarity.
                The score is the vector **distance**; lower values indicate
                closer matches.
        """
        if isinstance(self.embedding_function, EmbeddingsSchema):
            embedding = self.embedding_function.embed_query(query)
        return self.similarity_search_by_vector_with_relevance_scores(
            embedding=embedding,
            k=k,
            filter=filter,
            **kwargs,
        )

    @_handle_exceptions
    def similarity_search_by_vector_with_relevance_scores(
        self,
        embedding: list[float],
        k: int = 4,
        filter: dict[str, Any] | None = None,  # noqa: A002
    ) -> list[tuple[Document, float]]:
        """Return top-k documents for a query embedding, with relevance scores.

        Args:
            embedding: Embedding to look up documents similar to
            k: Number of Documents to return
            filter: Filter by metadata

        Returns:
            A list of `(Document, distance)` pairs ordered from most to least
                similar (smallest distance first).
        """
        docs_and_scores = []
        embedding_len = self.get_embedding_dimension()
        where_clause, fetch_clause = self._fetch_clauses(k)

        query = f"""
        SELECT id,
          {self._text_field},
          SYSTOOLS.BSON2JSON(metadata),
          vector_distance(embedding, VECTOR('{embedding}', {embedding_len}, FLOAT32),
          {_get_distance_function(self.distance_strategy)}) as distance
        FROM {self.table_name}
        {where_clause}
        ORDER BY distance
        {fetch_clause}
        """  # noqa: S608

        # Execute the query
        cursor = self.client.cursor()
        try:
            cursor.execute(query)
            results = cursor.fetchall()

            # Filter results if filter is provided
            for result in results:
                metadata = json.loads(result[2] if result[2] is not None else "{}")

                # Apply filtering based on the 'filter' dictionary
                if filter:
                    if all(metadata.get(key) in value for key, value in filter.items()):
                        doc = Document(
                            page_content=(result[1] if result[1] is not None else ""),
                            metadata=metadata,
                        )
                        distance = result[3]
                        docs_and_scores.append((doc, distance))
                else:
                    doc = Document(
                        page_content=(result[1] if result[1] is not None else ""),
                        metadata=metadata,
                    )
                    distance = result[3]
                    docs_and_scores.append((doc, distance))
        finally:
            cursor.close()
        return docs_and_scores

    @_handle_exceptions
    def similarity_search_by_vector_returning_embeddings(
        self,
        embedding: list[float],
        k: int,
        filter: dict[str, Any] | None = None,  # noqa: A002
    ) -> list[tuple[Document, float, np.ndarray]]:
        """Return top-k documents, their distances, and stored embeddings.

        Args:
            embedding: Embedding to look up documents similar to
            k: Number of Documents to return
            filter: Filter by metadata

        Returns:
            Tuples of `(document, distance, embedding_array)`, ordered from
                most to least similar (ascending distance)
        """
        documents = []
        embedding_len = self.get_embedding_dimension()
        where_clause, fetch_clause = self._fetch_clauses(k)

        query = f"""
        SELECT id,
          {self._text_field},
          SYSTOOLS.BSON2JSON(metadata),
          vector_distance(embedding, VECTOR('{embedding}', {embedding_len}, FLOAT32),
          {_get_distance_function(self.distance_strategy)}) as distance,
          embedding
        FROM {self.table_name}
        {where_clause}
        ORDER BY distance
        {fetch_clause}
        """  # noqa: S608

        # Execute the query
        cursor = self.client.cursor()
        try:
            cursor.execute(query)
            results = cursor.fetchall()

            for result in results:
                page_content_str = result[1] if result[1] is not None else ""
                metadata = json.loads(result[2] if result[2] is not None else "{}")

                # Apply filter if provided and matches; otherwise, add all
                # documents
                if not filter or all(
                    metadata.get(key) in value for key, value in filter.items()
                ):
                    document = Document(
                        page_content=page_content_str,
                        metadata=metadata,
                    )
                    distance = result[3]

                    # Assuming result[4] is already in the correct format;
                    # adjust if necessary
                    current_embedding = (
                        np.array(json.loads(result[4]), dtype=np.float32)
                        if result[4]
                        else np.empty(0, dtype=np.float32)
                    )

                    documents.append((document, distance, current_embedding))
        finally:
            cursor.close()
        return documents

    @_handle_exceptions
    def max_marginal_relevance_search_with_score_by_vector(
        self,
        embedding: list[float],
        *,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,  # noqa: A002
    ) -> list[tuple[Document, float]]:
        """Return docs and their similarity scores selected.

        Return docs and their similarity scores selected using the
        maximal marginal relevance.
        Maximal marginal relevance optimizes for similarity to query AND
        diversity among selected documents.

        Args:
            embedding: Embedding to look up documents similar to
            k: Number of Documents to return
            fetch_k: Number of Documents to fetch before filtering to
                pass to MMR algorithm
            lambda_mult: Number between 0 and 1 that determines the degree
                of diversity among the results with 0 corresponding
                to maximum diversity and 1 to minimum diversity
            filter: Filter by metadata

        Returns:
            List of Documents and similarity scores selected by maximal
                marginal relevance and score for each.
        """
        # Fetch documents and their scores
        docs_scores_embeddings = self.similarity_search_by_vector_returning_embeddings(
            embedding,
            fetch_k,
            filter=filter,
        )
        # Assuming documents_with_scores is a list of tuples (Document, score)

        # If you need to split documents and scores for processing (e.g.,
        # for MMR calculation)
        documents, scores, embeddings = (
            zip(*docs_scores_embeddings, strict=False)
            if docs_scores_embeddings
            else ([], [], [])
        )

        # Assume maximal_marginal_relevance method accepts embeddings and
        # scores, and returns indices of selected docs
        mmr_selected_indices = maximal_marginal_relevance(
            np.array(embedding, dtype=np.float32),
            list(embeddings),
            k=k,
            lambda_mult=lambda_mult,
        )

        # Filter documents based on MMR-selected indices and map scores
        return [(documents[i], scores[i]) for i in mmr_selected_indices]

    @_handle_exceptions
    @override
    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Return docs selected using the maximal marginal relevance.

        Maximal marginal relevance optimizes for similarity to query AND
        diversity among selected documents.

        Args:
            embedding: Embedding to look up documents similar to
            k: Number of Documents to return
            fetch_k: Number of Documents to fetch to pass to MMR algorithm.
            lambda_mult: Number between 0 and 1 that determines the degree
                of diversity among the results with 0 corresponding
                to maximum diversity and 1 to minimum diversity
            filter: Filter by metadata
            kwargs: Additional keyword args

        Returns:
            List of Documents selected by maximal marginal relevance
        """
        docs_and_scores = self.max_marginal_relevance_search_with_score_by_vector(
            embedding,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter,
        )
        return [doc for doc, _ in docs_and_scores]

    @_handle_exceptions
    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,  # noqa: A002
        **kwargs: Any,
    ) -> list[Document]:
        """Return docs selected using the maximal marginal relevance.

        Maximal marginal relevance optimizes for similarity to query AND
        diversity among selected documents.

        Args:
            query: Text to look up documents similar to
            k: Number of Documents to return
            fetch_k: Number of Documents to fetch to pass to MMR algorithm.
            lambda_mult: Number between 0 and 1 that determines the degree
                of diversity among the results with 0 corresponding
                to maximum diversity and 1 to minimum diversity
            filter: Filter by metadata
            kwargs: Additional keyword args

        Returns:
            List of Documents selected by maximal marginal relevance

        `max_marginal_relevance_search` requires that `query` returns matched
        embeddings alongside the match documents.
        """
        embedding = self._embed_query(query)
        return self.max_marginal_relevance_search_by_vector(
            embedding,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter,
            **kwargs,
        )

    @_handle_exceptions
    @override
    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> None:
        """Delete by vector IDs.

        Args:
            ids: List of ids to delete
            kwargs: Additional keyword args
        """
        if ids is None:
            error_msg = "No ids provided to delete."
            raise ValueError(error_msg)

        is_hashed = bool(ids) and all(re.fullmatch(r"[A-F0-9]{16}", _id) for _id in ids)

        if is_hashed:
            hashed_ids = ids  # use as-is
        else:
            # Compute SHA-256 hashes of the raw ids and truncate them
            hashed_ids = [
                hashlib.sha256(_id.encode("utf-8")).hexdigest()[:16].upper()
                for _id in ids
            ]

        # Constructing the SQL statement with individual placeholders
        placeholders = ", ".join("?" for _ in hashed_ids)

        ddl = f"DELETE FROM {self.table_name} WHERE id IN ({placeholders})"  # noqa: S608
        cursor = self.client.cursor()
        try:
            cursor.execute(ddl, hashed_ids)
            cursor.execute("COMMIT")
        finally:
            cursor.close()

    @classmethod
    @_handle_exceptions
    def from_texts(
        cls: type[DB2VS],
        texts: Iterable[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> DB2VS:
        """Return VectorStore initialized from texts and embeddings.

        Args:
            texts: Iterable of strings to add to the vectorstore
            embedding: Embedding to look up documents similar to
            metadatas: Optional list of metadatas associated with the texts
            kwargs: Additional keyword args

        Returns:
            A ready-to-use vector store with the provided texts loaded
        """
        client = kwargs.get("client")
        if client is None:
            error_msg = "client parameter is required..."
            raise ValueError(error_msg)
        params = kwargs.get("params", {})

        table_name = str(kwargs.get("table_name", "langchain"))

        # Validate before the existing table is dropped below.
        distance_strategy = _to_distance_strategy(
            kwargs.get("distance_strategy", Db2DistanceStrategy.EUCLIDEAN_DISTANCE),
        )

        query = kwargs.get("query", "What is a Db2 database")

        drop_table(client, table_name)

        vss = cls(
            client=client,
            embedding_function=embedding,
            table_name=table_name,
            distance_strategy=distance_strategy,
            query=query,
            params=params,
            approximate_search=kwargs.get("approximate_search", False),
            tablespace=kwargs.get("tablespace"),
        )
        vss.add_texts(texts=list(texts), metadatas=metadatas)
        return vss

    @_handle_exceptions
    def get_pks(self, expr: str | None = None) -> list[str]:
        """Get primary keys, optionally filtered by expr.

        Args:
            expr: SQL boolean expression to filter rows, e.g.:
                `id IN ('ABC123','DEF456')` or `title LIKE 'Abc%'`.
                If None, returns all rows.

        Returns:
            List of matching primary-key values.
        """
        sql = f"SELECT id FROM {self.table_name}"  # noqa: S608

        if expr:
            sql += f" WHERE {expr}"

        cursor = self.client.cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
        finally:
            cursor.close()

        return [row[0] for row in rows]

    @_handle_exceptions
    def create_index(
        self,
        index_name: str,
        *,
        if_exists: Literal["error", "skip", "replace"] = "error",
        parallel: int | None = None,
        neighbors: int | None = None,
        ef_construction: int | None = None,
    ) -> None:
        """Create a DiskANN vector index on the embedding column.

        Requires Db2 12.1.5 or later. Load the data first: the index is built
        from the rows already in the table.

        Searches only take advantage of the index reliably when the store is
        created with ``approximate_search=True``.

        Db2 limits the size of an index key by the page size of the table's
        tablespace. Roughly, the embedding dimension has to be below 256 on 4K
        pages, 512 on 8K, 1024 on 16K and 2048 on 32K. Use the ``tablespace``
        argument of ``DB2VS`` to create the table on larger pages.

        On Db2 12.1.5.0 a user without DBADM authority gets ``SQL0551N``. This is
        known issue DT498216, fixed in Db2 update 94858.

        The index uses the store's ``distance_strategy``, which must be
        ``EUCLIDEAN_DISTANCE``, ``EUCLIDEAN_SQUARED`` or ``COSINE``. Statistics
        are collected after the build so the optimizer can consider the index.

        Args:
            index_name: Name of the index, optionally schema-qualified. Unquoted
                names are case-insensitive.
            if_exists: What to do if this table already has an index of that
                name: ``"error"`` raises, ``"skip"`` keeps the existing index
                and ``"replace"`` drops and rebuilds it.
            parallel: Degree of parallelism for the build
                (``BUILD_PARALLELISM``)
            neighbors: Maximum links per graph node (``MAX_NODE_DEGREE``)
            ef_construction: Candidate list size used during the build
                (``BUILD_LIST_SIZE``)

        Raises:
            ValueError: If an argument is invalid, the distance strategy cannot
                be indexed, the index already exists and ``if_exists="error"``,
                or the name belongs to an index on another table
            RuntimeError: If Db2 fails to create the index

        ??? example "Example"

            ```python
            db2vs = DB2VS(
                embedding_function=embeddings,
                table_name="DOCS",
                client=db_client,
                approximate_search=True,
            )
            db2vs.add_texts(texts)
            db2vs.create_index("DOCS_VIDX", if_exists="replace")
            ```

        """
        if if_exists not in ("error", "skip", "replace"):
            error_msg = (
                f"if_exists must be 'error', 'skip' or 'replace'; got {if_exists!r}."
            )
            raise ValueError(error_msg)

        if self.distance_strategy not in _INDEXABLE_STRATEGIES:
            supported = ", ".join(strategy.value for strategy in _INDEXABLE_STRATEGIES)
            error_msg = (
                f"distance_strategy {self.distance_strategy.value} cannot be used "
                f"with a vector index. Use one of: {supported}."
            )
            raise ValueError(error_msg)

        options = {
            "BUILD_PARALLELISM": parallel,
            "MAX_NODE_DEGREE": neighbors,
            "BUILD_LIST_SIZE": ef_construction,
        }
        # These values are written into the DDL, so only accept real integers.
        for keyword, value in options.items():
            if value is not None and (type(value) is not int or value < 1):
                error_msg = f"{keyword} must be a positive integer; got {value!r}."
                raise ValueError(error_msg)

        index_schema, index = _parse_name(index_name)
        table_schema, table = _parse_name(self.table_name)
        current_schema = _current_schema(self.client)
        index_schema = index_schema or current_schema
        table_schema = table_schema or current_schema
        qualified_index = _quote_name(index_schema, index)
        qualified_table = _quote_name(table_schema, table)

        indexed_table = self._find_indexed_table(index_schema, index)
        if indexed_table is not None:
            if indexed_table != (table_schema, table):
                error_msg = (
                    f"Index name {index_name} is already used by an index on "
                    f"{'.'.join(indexed_table)}."
                )
                raise ValueError(error_msg)
            if if_exists == "skip":
                logger.info("Index %s already exists, skipping.", index_name)
                return
            if if_exists == "error":
                error_msg = (
                    f"Index {index_name} already exists. "
                    "Use if_exists='skip' or if_exists='replace'."
                )
                raise ValueError(error_msg)

        ddl = (
            f"CREATE VECTOR INDEX {qualified_index} ON {qualified_table} (embedding) "
            f"WITH DISTANCE {_get_distance_function(self.distance_strategy)}"
        )
        for keyword, value in options.items():
            if value is not None:
                ddl += f" {keyword} {value}"

        cursor = self.client.cursor()
        try:
            # Drop and create in one unit of work, so a failed rebuild keeps
            # the old index.
            if indexed_table is not None:
                cursor.execute(f"DROP INDEX {qualified_index}")
            cursor.execute(ddl)
            self.client.commit()
        except Exception as ex:
            self.client.rollback()
            self._raise_index_error(ex)
            raise
        finally:
            cursor.close()
        logger.info("Index %s created on %s.", index_name, self.table_name)

        self._collect_statistics(qualified_table)

    def _raise_index_error(self, error: Exception) -> None:
        """Replace known ``CREATE VECTOR INDEX`` errors with actionable ones."""
        message = str(error)
        if "SQL0614N" in message:
            error_msg = (
                f"The embeddings in {self.table_name} are too large to index on "
                "its page size. Create the table in a tablespace with larger pages "
                f"(see the DB2VS tablespace argument). Db2 reported: {message}"
            )
            raise ValueError(error_msg) from error
        if "SQL0551N" in message and "SYSIBM.AGT" in message:
            error_msg = (
                "This Db2 build requires DBADM authority to create a vector index "
                "(known issue DT498216, fixed in Db2 update 94858 for 12.1.5). "
                f"Db2 reported: {message}"
            )
            raise RuntimeError(error_msg) from error

    def _find_indexed_table(self, schema: str, index: str) -> tuple[str, str] | None:
        """Return the table an index belongs to, or ``None`` if there is none."""
        cursor = self.client.cursor()
        try:
            cursor.execute(
                "SELECT TABSCHEMA, TABNAME FROM SYSCAT.INDEXES "
                "WHERE INDSCHEMA = ? AND INDNAME = ?",
                (schema, index),
            )
            row = cursor.fetchone()
        finally:
            cursor.close()
        return (row[0].rstrip(), row[1]) if row else None

    def _collect_statistics(self, qualified_table: str) -> None:
        """Run ``RUNSTATS`` on the table. A failure is logged, not raised."""
        command = (
            f"RUNSTATS ON TABLE {qualified_table} "
            "WITH DISTRIBUTION AND DETAILED INDEXES ALL"
        )
        cursor = self.client.cursor()
        try:
            cursor.execute("CALL SYSPROC.ADMIN_CMD(?)", (command,))
            self.client.commit()
        except Exception:
            logger.warning(
                "RUNSTATS failed for table %s. Run it manually so the optimizer "
                "can use the new index.",
                qualified_table,
                exc_info=True,
            )
        finally:
            cursor.close()
