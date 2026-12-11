"""Test Db2 AI Vector Search functionality."""

import os
import threading
import uuid
from collections.abc import Generator
from typing import Any
from unittest.mock import patch

import pytest
from ibm_db_dbi import Connection  # type: ignore[import-untyped]
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_db2.db2vs import (
    DB2VS,
    Db2DistanceStrategy,
    _create_table,
    _table_exists,
    clear_table,
    drop_index,
    drop_table,
)

VECTOR_DIM = 768

SIMILARITY_SEARCH_TEXTS = ["Yash", "Varanasi", "Yashaswi", "Mumbai", "BengaluruYash"]
SIMILARITY_SEARCH_METADATAS = [
    {"id": "hello"},
    {"id": "105"},
    {"id": "106"},
    {"id": "yash"},
    {"id": "108"},
]
SIMILARITY_SEARCH_QUERY = "YashB"
SIMILARITY_SEARCH_FILTER = {"id": ["106", "108", "yash"]}


@pytest.mark.xfail
def test_table_exists_for_existing_and_non_existing(
    ibm_db_dbi_connection: Connection,
) -> None:
    try:
        _create_table(ibm_db_dbi_connection, "TB1", 8148)

        # Existing table -> True
        assert _table_exists(ibm_db_dbi_connection, "TB1")

        # Non-existing table -> False
        assert not _table_exists(ibm_db_dbi_connection, "TableNonExist")
    finally:
        try:
            drop_table(ibm_db_dbi_connection, "TB1")
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_table_exists_is_case_insensitive_for_unquoted_names(
    ibm_db_dbi_connection: Connection,
) -> None:
    try:
        _create_table(ibm_db_dbi_connection, "TB1", 8148)

        # Mixed case lookup should still succeed for unquoted identifiers
        assert _table_exists(ibm_db_dbi_connection, "Tb1")
    finally:
        try:
            drop_table(ibm_db_dbi_connection, "TB1")
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_table_exists_with_quoted_unicode_identifier(
    ibm_db_dbi_connection: Connection,
) -> None:
    # Note: quoted identifiers are case-sensitive and allow Unicode
    name = '"表格"'
    try:
        _create_table(ibm_db_dbi_connection, name, 545)
        assert _table_exists(ibm_db_dbi_connection, name)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, name)
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    ("table_name", "expected_regex"),
    [
        ("123", r"SQL0104N"),  # Invalid token
        ("", r"SQL0104N"),  # Empty string -> syntax error
        ("!!4", r"SQL0007N"),  # Invalid character
        ("x" * 129, r"SQL0107N"),  # Identifier too long (>128)
    ],
)
def test_table_exists_raises_for_invalid_names(
    ibm_db_dbi_connection: Connection, table_name: str, expected_regex: str
) -> None:
    with pytest.raises(Exception, match=expected_regex):
        _table_exists(ibm_db_dbi_connection, table_name)


@pytest.mark.xfail
def test_create_table_basic_and_duplicate(ibm_db_dbi_connection: Connection) -> None:
    try:
        _create_table(ibm_db_dbi_connection, "HELLO", 100)
        _create_table(ibm_db_dbi_connection, "HELLO", 110)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, "HELLO")
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    ("name", "dim"),
    [
        ("Hello123", 8148),  # valid ascii identifier
        ("T2", int("1000")),  # dimension provided via int conversion
        ("T3", 100),  # dimension via variable
        ("T10", 1 + 500),  # dimension via arithmetic
        ('"T5"', 128),  # quoted identifier
        ("TaBlE", 128),  # toggle case
    ],
)
def test_create_table_various_valid_inputs(
    ibm_db_dbi_connection: Connection, name: str, dim: int
) -> None:
    """
    Create new HELLO (dim=100) -> OK
    Call create again HELLO (dim=110) -> should not error (e.g., logs "already exists")
    """
    try:
        _create_table(ibm_db_dbi_connection, name, dim)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, name)
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_create_table_with_quoted_unicode(ibm_db_dbi_connection: Connection) -> None:
    """
    New table - "表格" (quoted), dim=545 -> OK
    """
    name = '"表格"'
    try:
        _create_table(ibm_db_dbi_connection, name, 545)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, name)
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_create_table_with_schema_name(ibm_db_dbi_connection: Connection) -> None:
    """
    <schema.table> e.g., U1.TB4, dim=128 -> OK
    """
    name = "U1.TB4"
    try:
        _create_table(ibm_db_dbi_connection, name, 128)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, name)
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_create_table_from_string_ops_in_name(
    ibm_db_dbi_connection: Connection,
) -> None:
    """
    Name via string ops: "YaSh".replace("aS","ok") -> "Yokh"
    """
    name = "YaSh".replace("aS", "ok")
    try:
        _create_table(ibm_db_dbi_connection, name, 500)
    finally:
        try:
            drop_table(ibm_db_dbi_connection, name)
        finally:
            ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    ("name", "dim", "regex"),
    [
        ("123", 100, r"SQL0104N"),  # invalid table name (starts with digit)
        ("", 128, r"SQL0104N"),  # empty string
        ('""', 128, r"SQL0104N"),  # empty quoted identifier
        ("H\nello", 545, r"SQL0104N"),  # unexpected token from newline/multiline
    ],
)
def test_create_table_raises_for_invalid_names(
    ibm_db_dbi_connection: Connection, name: str, dim: int, regex: str
) -> None:
    with pytest.raises(Exception, match=regex):
        _create_table(ibm_db_dbi_connection, name, dim)
    ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    ("name", "dim", "regex"),
    [
        ("T1", 65536, r"SQL0604N"),  # VECTOR column exceeds supported dimension
        ("T1", 0, r"SQL0604N"),  # unsupported dimension length 0
        ("T1", -1, r"SQL0104N"),  # unexpected token "-" (negative)
    ],
)
def test_create_table_raises_for_invalid_dimensions(
    ibm_db_dbi_connection: Connection, name: str, dim: int, regex: str
) -> None:
    with pytest.raises(Exception, match=regex):
        _create_table(ibm_db_dbi_connection, name, dim)
    ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_two_records_with_metadata(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Add 2 records with metadata that includes explicit IDs -> OK
    """
    texts = ["David", "Vectoria"]
    metadata = [
        {"id": "100", "link": "Document Example Test 1"},
        {"id": "101", "link": "Document Example Test 2"},
    ]
    table = "TB1"
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, metadata)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_two_records_metadata_without_ids_generates_ids(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Metadata present but no 'id' -> IDs should be generated -> OK
    """
    texts = ["David", "Vectoria"]
    metadata_no_id = [
        {"link": "Document Example Test 1"},
        {"link": "Document Example Test 2"},
    ]
    table = "TB2"
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, metadata_no_id)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_three_records_partial_metadata_ids(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Some metadata items have 'id', others don't -> missing IDs generated -> OK
    """
    texts = ["David", "Vectoria", "John"]
    metadata_partial = [
        {"id": "100", "link": "Document Example Test 1"},
        {"link": "Document Example Test 2"},
        {"link": "Document Example Test 3"},
    ]
    table = "TB2A"
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, metadata_partial)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_records_without_metadata_generates_ids(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    No metadata/ids provided -> IDs should be generated -> OK
    """
    table = "TB3"
    texts = ["Sam", "John"]
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    ("table", "ids_override"),
    [
        ("TB4", ["114", "124"]),  # normal strings
        ("TB5", ["", "134"]),  # one empty string
        (
            "TB6",
            [
                """Good afternoon
my friends""",
                "India",
            ],
        ),  # multi-line string
        ("TB7", ['"Good afternoon"', '"India"']),  # quoted strings as IDs
    ],
)
def test_add_records_with_ids_variations(
    ibm_db_dbi_connection: Connection,
    hf_embeddings: HuggingFaceEmbeddings,
    table: str,
    ids_override: list,
) -> None:
    """
    Various 'ids' inputs -> OK
    """
    texts = ["Sam", "John"]
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, ids=ids_override)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_records_with_ids_and_metadata_prefers_ids(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Both 'ids' and 'metadata' provided -> IDs from 'ids' are used -> OK
    """
    table = "TB9"
    texts = ["Sam 6", "John 6"]
    ids = ["1", "2"]
    metadata = [
        {"id": "102", "link": "Document Example", "stream": "Science"},
        {"id": "104", "link": "Document Example 45"},
    ]
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, metadata, ids=ids)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_many_records_bulk(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Add ~10k records -> OK
    """
    table = "TB10"
    texts = [f"Sam{i}" for i in range(1, 10000)]
    ids = [f"Hello{i}" for i in range(1, 10000)]
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vs_obj.add_texts(texts, ids=ids)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_records_duplicate_ids_raises(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Duplicate IDs -> expect SQL0803N (unique/PK violation)
    """
    table = "TB8"
    texts = ["Sam", "John"]
    ids = ["118", "118"]
    try:
        vs_obj = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        with pytest.raises(Exception, match=r"SQL0803N"):
            vs_obj.add_texts(texts, ids=ids)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_two_different_records_concurrently(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Two different inserts concurrently -> both succeed
    """
    table = f"TB11_{uuid.uuid4().hex[:8]}"
    errors = []

    # Pre-create the table to avoid DDL races (if your suite has a helper)
    _create_table(ibm_db_dbi_connection, table, VECTOR_DIM)

    def add(val: str) -> None:
        try:
            vs = DB2VS(
                hf_embeddings,
                table,
                ibm_db_dbi_connection,
                Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
            )
            vs.add_texts([val], ids=[val])
            ibm_db_dbi_connection.commit()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    try:
        t1 = threading.Thread(target=add, args=("Sam",))
        t2 = threading.Thread(target=add, args=("John",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
    finally:
        # TODO: assert not errors, f"Unexpected errors in concurrent add: {errors}"
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_add_two_same_records_concurrently_conflict(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Two identical inserts concurrently -> one should fail with PK violation
    """
    table = f"TB12_{uuid.uuid4().hex[:8]}"
    errors = []

    # Pre-create the table to avoid DDL races (if your suite has a helper)
    _create_table(ibm_db_dbi_connection, table, VECTOR_DIM)

    def add(val: str) -> None:
        try:
            vs = DB2VS(
                hf_embeddings,
                table,
                ibm_db_dbi_connection,
                Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
            )
            vs.add_texts([val], ids=[val])
            ibm_db_dbi_connection.commit()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    try:
        t1 = threading.Thread(target=add, args=("Sam",))
        t2 = threading.Thread(target=add, args=("Sam",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        # TODO: Expect at least one PK/unique-key violation
        #  assert any("SQL0803N" in str(e) for e in errors)"
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_embed_single_document(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Embed a single string -> returns one vector with expected dimension
    """
    table = f"TB7_{uuid.uuid4().hex[:8]}"
    try:
        vs = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        out = vs._embed_documents(["Sam"])
        assert isinstance(out, list)
        assert len(out) == 1
        assert isinstance(out[0], (list, tuple))
        assert len(out[0]) == VECTOR_DIM
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_embed_multiple_documents(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Embed a list of strings -> returns N vectors with expected dimension
    """
    table = f"TB7_{uuid.uuid4().hex[:8]}"
    docs = ["hello", "yash"]
    try:
        vs = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        out = vs._embed_documents(docs)
        assert isinstance(out, list)
        assert len(out) == len(docs)
        for vec in out:
            assert isinstance(vec, (list, tuple))
            assert len(vec) == VECTOR_DIM
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    "query",
    [
        "Sam",
        pytest.param("", id="empty"),
    ],
)
def test_embed_query(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings, query: str
) -> None:
    table = f"TB8_{uuid.uuid4().hex[:8]}"
    try:
        vs = DB2VS(
            hf_embeddings,
            table,
            ibm_db_dbi_connection,
            Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        )
        vec = vs._embed_query(query)
        assert isinstance(vec, (list, tuple))
        assert len(vec) == VECTOR_DIM
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    "strategy",
    [
        Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        Db2DistanceStrategy.DOT_PRODUCT,
        Db2DistanceStrategy.COSINE,
    ],
)
def test_similarity_search_basic_and_filtered(
    ibm_db_dbi_connection: Connection,
    hf_embeddings: HuggingFaceEmbeddings,
    strategy: Db2DistanceStrategy,
) -> None:
    table = f"TB10_{uuid.uuid4().hex[:8]}"
    try:
        vs = DB2VS(hf_embeddings, table, ibm_db_dbi_connection, strategy)

        vs.add_texts(SIMILARITY_SEARCH_TEXTS, SIMILARITY_SEARCH_METADATAS)

        res = vs.similarity_search(SIMILARITY_SEARCH_QUERY, k=2)
        assert isinstance(res, list)
        assert len(res) <= 2
        assert all(hasattr(d, "page_content") for d in res)

        res_f = vs.similarity_search(
            SIMILARITY_SEARCH_QUERY, k=2, filter=SIMILARITY_SEARCH_FILTER
        )
        assert isinstance(res_f, list)
        assert len(res_f) <= 2

        allowed = set(SIMILARITY_SEARCH_FILTER["id"])
        for d in res_f:
            mid = (d.metadata or {}).get("id")
            assert mid in allowed
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    "strategy",
    [
        Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        Db2DistanceStrategy.DOT_PRODUCT,
        Db2DistanceStrategy.COSINE,
    ],
)
def test_similarity_search_with_score_basic_and_filtered(
    ibm_db_dbi_connection: Connection,
    hf_embeddings: HuggingFaceEmbeddings,
    strategy: Db2DistanceStrategy,
) -> None:
    table = f"TB11_{uuid.uuid4().hex[:8]}"
    try:
        vs = DB2VS(hf_embeddings, table, ibm_db_dbi_connection, strategy)

        vs.add_texts(SIMILARITY_SEARCH_TEXTS, SIMILARITY_SEARCH_METADATAS)

        res = vs.similarity_search_with_score(SIMILARITY_SEARCH_QUERY, k=2)
        assert isinstance(res, list)
        assert len(res) <= 2
        for doc, score in res:
            assert hasattr(doc, "page_content")
            assert isinstance(score, (int, float))

        res_f = vs.similarity_search_with_score(
            SIMILARITY_SEARCH_QUERY, k=2, filter=SIMILARITY_SEARCH_FILTER
        )
        assert isinstance(res_f, list)
        assert len(res_f) <= 2
        allowed = set(SIMILARITY_SEARCH_FILTER["id"])
        for doc, score in res_f:
            assert isinstance(score, (int, float))
            mid = (doc.metadata or {}).get("id")
            assert mid in allowed
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
@pytest.mark.parametrize(
    "strategy",
    [
        Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
        Db2DistanceStrategy.DOT_PRODUCT,
        Db2DistanceStrategy.COSINE,
    ],
)
def test_mmr_search_basic_and_filtered(
    ibm_db_dbi_connection: Connection,
    hf_embeddings: HuggingFaceEmbeddings,
    strategy: Db2DistanceStrategy,
) -> None:
    table = f"TB12_{uuid.uuid4().hex[:8]}"
    try:
        vs = DB2VS(hf_embeddings, table, ibm_db_dbi_connection, strategy)

        vs.add_texts(SIMILARITY_SEARCH_TEXTS, SIMILARITY_SEARCH_METADATAS)

        res = vs.max_marginal_relevance_search(
            SIMILARITY_SEARCH_QUERY, k=2, fetch_k=20, lambda_mult=0.5
        )
        assert isinstance(res, list)
        assert len(res) <= 2

        ids = [(d.metadata or {}).get("id") for d in res]
        assert len(ids) == len(set(ids))

        res_f = vs.max_marginal_relevance_search(
            SIMILARITY_SEARCH_QUERY,
            k=2,
            fetch_k=20,
            lambda_mult=0.5,
            filter=SIMILARITY_SEARCH_FILTER,
        )
        assert isinstance(res_f, list)
        assert len(res_f) <= 2
        allowed = set(SIMILARITY_SEARCH_FILTER["id"])
        for d in res_f:
            mid = (d.metadata or {}).get("id")
            assert mid in allowed
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_get_pks_empty_on_new_table(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    table = f"GET_PKS_{uuid.uuid4().hex[:8]}"
    try:
        db2vs = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
        )
        pks = db2vs.get_pks()
        assert isinstance(pks, list)
        assert len(pks) == 0
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_get_pks_after_add_texts(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    table = f"GET_PKS_{uuid.uuid4().hex[:8]}"
    try:
        db2vs = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
        )
        db2vs.add_texts(texts=["Josh", "Mary"])
        pks = db2vs.get_pks()
        assert isinstance(pks, list)
        assert len(pks) >= 2
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_get_pks_after_clear_is_empty(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    table = f"GET_PKS_{uuid.uuid4().hex[:8]}"
    try:
        db2vs = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
        )
        db2vs.add_texts(texts=["Josh", "Mary"])
        pks_before = db2vs.get_pks()
        assert len(pks_before) >= 2

        clear_table(client=ibm_db_dbi_connection, table_name=table)

        pks_after = db2vs.get_pks()
        assert isinstance(pks_after, list)
        assert len(pks_after) == 0
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_custom_text_field_is_set(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Instance respects a non-default text_field.
    """
    table = f"unique_{uuid.uuid4().hex[:8]}"
    try:
        db2vs = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
            text_field="text_v2",
        )
        assert db2vs._text_field == "text_v2"
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_similarity_search_works_with_custom_text_field(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    Adding & searching works when using a custom text_field.
    """
    table = f"unique_{uuid.uuid4().hex[:8]}"
    try:
        db2vs = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
            text_field="text_v2",
        )
        db2vs.add_texts(texts=["Josh", "Mary"])
        res = db2vs.similarity_search(query="Mary", k=2)
        assert isinstance(res, list)
        assert len(res) >= 1
        assert any("Mary" in d.page_content for d in res)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


@pytest.mark.xfail
def test_default_instance_fails_when_table_uses_custom_text_field(
    ibm_db_dbi_connection: Connection, hf_embeddings: HuggingFaceEmbeddings
) -> None:
    """
    If the table was created with a custom text_field, a default-instance
    (using default text column) should fail with SQL0206N (column not found).
    """
    table = f"unique_{uuid.uuid4().hex[:8]}"
    try:
        db2vs_custom = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
            text_field="text_v2",
        )
        db2vs_custom.add_texts(texts=["Josh", "Mary"])

        db2vs_default = DB2VS(
            embedding_function=hf_embeddings,
            table_name=table,
            client=ibm_db_dbi_connection,
        )
        with pytest.raises(Exception, match="SQL0206N"):
            db2vs_default.similarity_search(query="Mary", k=2)
    finally:
        drop_table(ibm_db_dbi_connection, table)
        ibm_db_dbi_connection.commit()


# ---------------------------------------------------------------------------
# Vector indexes (Db2 12.1.5 or later)
# ---------------------------------------------------------------------------

INDEXABLE_STRATEGIES = [
    Db2DistanceStrategy.EUCLIDEAN_DISTANCE,
    Db2DistanceStrategy.EUCLIDEAN_SQUARED,
    Db2DistanceStrategy.COSINE,
]

INDEX_TEXTS = [
    "Db2 is IBM's relational database management system.",
    "Paris is the capital of France.",
    "Rust guarantees memory safety without garbage collection.",
    "The weather in Bangalore is pleasant in winter.",
]


class _FakeEmbeddings(DeterministicFakeEmbedding):
    """Deterministic embeddings made of plain floats, like real models return."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(value) for value in super().embed_query(text)]


def _unique(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def table_name(ibm_db_dbi_connection: Connection) -> Generator[str, None, None]:
    """A unique table name. Dropping the table also drops its indexes."""
    name = _unique("vidx")
    yield name
    drop_table(ibm_db_dbi_connection, name)


def _query(connection: Connection, sql: str, params: tuple = ()) -> list:
    cursor = connection.cursor()
    try:
        cursor.execute(sql, params)
        return cursor.fetchall()
    finally:
        cursor.close()


def _execute(connection: Connection, sql: str) -> None:
    cursor = connection.cursor()
    try:
        cursor.execute(sql)
        connection.commit()
    finally:
        cursor.close()


def _vector_indexes(connection: Connection, table: str) -> list[str]:
    rows = _query(
        connection,
        "SELECT INDNAME FROM SYSCAT.INDEXES "
        "WHERE TABNAME = ? AND INDEXTYPE = 'VANN' ORDER BY INDNAME",
        (table.upper(),),
    )
    return [row[0] for row in rows]


def _executed_search(db2vs: DB2VS, query: str) -> str:
    """Return the SQL that ``similarity_search`` sends to Db2."""
    statements: list[str] = []
    new_cursor = db2vs.client.cursor

    def recording_cursor() -> Any:  # noqa: ANN401
        cursor = new_cursor()
        execute = cursor.execute

        def record(sql: str, *args: Any) -> Any:  # noqa: ANN401
            statements.append(sql)
            return execute(sql, *args)

        cursor.execute = record
        return cursor

    with patch.object(db2vs.client, "cursor", recording_cursor):
        db2vs.similarity_search(query, k=2)
    return statements[-1]


def _plan_objects(connection: Connection, sql: str) -> set[str]:
    """Return the names of the objects in the access plan Db2 picks for ``sql``."""
    explain_tables = _query(
        connection,
        "SELECT 1 FROM SYSCAT.TABLES "
        "WHERE TABSCHEMA = CURRENT SCHEMA AND TABNAME = 'EXPLAIN_INSTANCE'",
    )
    if not explain_tables:
        _execute(
            connection,
            "CALL SYSPROC.SYSINSTALLOBJECTS('EXPLAIN', 'C', "
            "CAST(NULL AS VARCHAR(128)), CURRENT SCHEMA)",
        )
    _execute(connection, "DELETE FROM EXPLAIN_INSTANCE")
    _execute(connection, f"EXPLAIN PLAN FOR {sql}")
    return {
        row[0] for row in _query(connection, "SELECT OBJECT_NAME FROM EXPLAIN_OBJECT")
    }


@pytest.mark.xfail
@pytest.mark.parametrize("strategy", INDEXABLE_STRATEGIES)
def test_create_index_then_search(
    ibm_db_dbi_connection: Connection,
    hf_embeddings: HuggingFaceEmbeddings,
    table_name: str,
    strategy: Db2DistanceStrategy,
) -> None:
    db2vs = DB2VS(
        hf_embeddings,
        table_name,
        ibm_db_dbi_connection,
        distance_strategy=strategy,
        approximate_search=True,
        tablespace=os.environ.get("DB2_TABLESPACE") or None,
    )
    db2vs.add_texts(INDEX_TEXTS)
    index = f"ix_{table_name}"

    db2vs.create_index(index)

    assert _vector_indexes(ibm_db_dbi_connection, table_name) == [index.upper()]
    results = db2vs.similarity_search("What is the French capital?", k=2)
    assert results[0].page_content == "Paris is the capital of France."
    assert len(db2vs.max_marginal_relevance_search("databases", k=2)) == 2


@pytest.mark.xfail
@pytest.mark.parametrize("approximate", [True, False])
def test_only_approximate_search_can_use_the_index(
    ibm_db_dbi_connection: Connection, table_name: str, *, approximate: bool
) -> None:
    db2vs = DB2VS(
        _FakeEmbeddings(size=32),
        table_name,
        ibm_db_dbi_connection,
        approximate_search=approximate,
    )
    db2vs.add_texts([f"document {i}" for i in range(200)])
    index = f"ix_{table_name}".upper()
    db2vs.create_index(index)
    # Report a large table so the optimizer does not just scan these few rows.
    _execute(
        ibm_db_dbi_connection,
        "UPDATE SYSSTAT.TABLES SET CARD = 1000000, NPAGES = 100000, FPAGES = 100000 "  # noqa: S608
        f"WHERE TABSCHEMA = CURRENT SCHEMA AND TABNAME = '{table_name.upper()}'",
    )

    sql = _executed_search(db2vs, "document 7")

    assert (index in _plan_objects(ibm_db_dbi_connection, sql)) is approximate


@pytest.mark.xfail
def test_rows_changed_after_create_index_are_searchable(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    db2vs = DB2VS(
        _FakeEmbeddings(size=32),
        table_name,
        ibm_db_dbi_connection,
        approximate_search=True,
    )
    db2vs.add_texts([f"document {i}" for i in range(20)])
    db2vs.create_index(f"ix_{table_name}")

    db2vs.add_texts(["added later"], ids=["late"])
    assert db2vs.similarity_search("added later", k=1)[0].page_content == "added later"

    db2vs.delete(["late"])
    results = db2vs.similarity_search("added later", k=1)
    assert results[0].page_content != "added later"


@pytest.mark.xfail
def test_create_index_with_build_options(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    db2vs = DB2VS(_FakeEmbeddings(size=32), table_name, ibm_db_dbi_connection)
    db2vs.add_texts(["a", "b", "c"])
    index = f"ix_{table_name}"

    db2vs.create_index(index, parallel=2, neighbors=32, ef_construction=64)

    assert _vector_indexes(ibm_db_dbi_connection, table_name) == [index.upper()]


@pytest.mark.xfail
def test_create_index_if_exists(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    db2vs = DB2VS(_FakeEmbeddings(size=32), table_name, ibm_db_dbi_connection)
    db2vs.add_texts(["a", "b", "c"])
    index = f"ix_{table_name}"
    db2vs.create_index(index)

    with pytest.raises(ValueError, match="already exists"):
        db2vs.create_index(index)
    db2vs.create_index(index.upper(), if_exists="skip")
    db2vs.create_index(index, if_exists="replace")

    assert _vector_indexes(ibm_db_dbi_connection, table_name) == [index.upper()]


@pytest.mark.xfail
def test_failed_replace_keeps_the_existing_index(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    db2vs = DB2VS(_FakeEmbeddings(size=32), table_name, ibm_db_dbi_connection)
    db2vs.add_texts(["a", "b", "c"])
    index = f"ix_{table_name}"
    db2vs.create_index(index)

    with pytest.raises(RuntimeError, match="SQL0405N"):
        db2vs.create_index(index, if_exists="replace", neighbors=100000)

    assert _vector_indexes(ibm_db_dbi_connection, table_name) == [index.upper()]


@pytest.mark.xfail
def test_create_index_never_replaces_another_tables_index(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    other_table = _unique("vidx_other")
    index = f"ix_{table_name}"
    embedding = _FakeEmbeddings(size=32)
    try:
        other = DB2VS(embedding, other_table, ibm_db_dbi_connection)
        other.add_texts(["a"])
        other.create_index(index)
        db2vs = DB2VS(embedding, table_name, ibm_db_dbi_connection)

        with pytest.raises(ValueError, match="already used"):
            db2vs.create_index(index, if_exists="replace")

        assert _vector_indexes(ibm_db_dbi_connection, other_table) == [index.upper()]
    finally:
        drop_table(ibm_db_dbi_connection, other_table)


@pytest.mark.xfail
def test_create_index_with_delimited_names(
    ibm_db_dbi_connection: Connection,
) -> None:
    table = f'"{_unique("Mixed Case")}"'
    try:
        db2vs = DB2VS(_FakeEmbeddings(size=32), table, ibm_db_dbi_connection)
        db2vs.add_texts(["a", "b", "c"])

        db2vs.create_index('"My Index"')
        db2vs.create_index('"My Index"', if_exists="skip")

        drop_index(ibm_db_dbi_connection, '"My Index"')
    finally:
        drop_table(ibm_db_dbi_connection, table)


@pytest.mark.xfail
def test_drop_index(ibm_db_dbi_connection: Connection, table_name: str) -> None:
    db2vs = DB2VS(_FakeEmbeddings(size=32), table_name, ibm_db_dbi_connection)
    db2vs.add_texts(["a", "b", "c"])
    index = f"ix_{table_name}"
    db2vs.create_index(index)

    drop_index(ibm_db_dbi_connection, index)
    drop_index(ibm_db_dbi_connection, index)  # already gone, must not raise

    assert _vector_indexes(ibm_db_dbi_connection, table_name) == []


@pytest.mark.xfail
def test_create_index_explains_the_page_size_limit(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    tablespace = os.environ.get("DB2_TABLESPACE")
    if not tablespace:
        pytest.skip("DB2_TABLESPACE is not configured")
    # Too wide to index on any page size.
    db2vs = DB2VS(
        _FakeEmbeddings(size=2048),
        table_name,
        ibm_db_dbi_connection,
        tablespace=tablespace,
    )
    db2vs.add_texts(["a"])

    with pytest.raises(ValueError, match="too large to index"):
        db2vs.create_index(f"ix_{table_name}")


@pytest.mark.xfail
def test_from_texts_accepts_community_distance_strategy(
    ibm_db_dbi_connection: Connection, table_name: str
) -> None:
    db2vs = DB2VS.from_texts(
        ["a", "b"],
        _FakeEmbeddings(size=32),
        client=ibm_db_dbi_connection,
        table_name=table_name,
        distance_strategy=DistanceStrategy.COSINE,
    )

    assert db2vs.distance_strategy is Db2DistanceStrategy.COSINE
    assert len(db2vs.similarity_search("a", k=2)) == 2


@pytest.mark.xfail
def test_non_dbadm_user_can_create_index(
    limited_privilege_connection: Connection,
) -> None:
    """A user without DBADM can build an index once Db2 has the DT498216 fix.

    Builds without the fix must fail with an error that names the problem.
    """
    user = os.environ["DB2_LIMITED_USER"].upper()
    dbadm = _query(
        limited_privilege_connection,
        "SELECT COALESCE(MAX(DBADMAUTH), 'N') FROM SYSCAT.DBAUTH WHERE GRANTEE = ?",
        (user,),
    )
    assert dbadm[0][0] == "N", f"{user} has DBADM, so this test proves nothing"

    table = _unique("vidx_limited")
    try:
        db2vs = DB2VS(_FakeEmbeddings(size=32), table, limited_privilege_connection)
        db2vs.add_texts(["a", "b", "c"])

        try:
            db2vs.create_index(f"ix_{table}")
        except RuntimeError as error:
            if "DT498216" not in str(error):
                raise
            pytest.skip("This Db2 build still requires DBADM (DT498216)")

        assert _vector_indexes(limited_privilege_connection, table) == [
            f"IX_{table.upper()}"
        ]
    finally:
        drop_table(limited_privilege_connection, table)
