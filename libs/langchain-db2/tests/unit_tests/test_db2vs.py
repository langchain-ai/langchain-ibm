from collections.abc import Callable
from enum import Enum
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.embeddings.fake import DeterministicFakeEmbedding

from langchain_db2 import DB2VS, Db2DistanceStrategy, drop_index
from langchain_db2.db2vs import _parse_name, _quote_name


def test_init() -> None:
    """Test that the DB2VS class can be initialized."""
    client = MagicMock()
    embedding = DeterministicFakeEmbedding(size=100)
    table_name = "foo"
    db2vs = DB2VS(embedding, table_name, client)
    assert db2vs is not None
    assert isinstance(db2vs, DB2VS)
    assert len(client.mock_calls) == 3


def _make_db2vs(**kwargs: Any) -> tuple[DB2VS, MagicMock]:
    client = MagicMock()
    db2vs = DB2VS(DeterministicFakeEmbedding(size=4), "test_table", client, **kwargs)
    client.reset_mock()
    return db2vs, client


def _catalog(client: MagicMock, index_on: tuple[str, str] | None = None) -> None:
    """Answer the CURRENT SCHEMA lookup, then the SYSCAT.INDEXES lookup."""
    client.cursor.return_value.fetchone.side_effect = [("APP     ",), index_on]


def _executed(client: MagicMock) -> list[str]:
    return [c.args[0] for c in client.cursor.return_value.execute.call_args_list]


def _ddl(client: MagicMock) -> list[str]:
    return [sql for sql in _executed(client) if sql.startswith(("CREATE", "DROP"))]


# ---------------------------------------------------------------------------
# distance strategy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [Db2DistanceStrategy.COSINE, DistanceStrategy.COSINE, "COSINE"],
)
def test_distance_strategy_accepts_equivalent_values(value: str | Enum) -> None:
    db2vs, _ = _make_db2vs(distance_strategy=value)

    assert db2vs.distance_strategy is Db2DistanceStrategy.COSINE


def test_invalid_distance_strategy_raises_before_touching_db2() -> None:
    client = MagicMock()

    with pytest.raises(ValueError, match="Unsupported distance strategy"):
        DB2VS(
            DeterministicFakeEmbedding(size=4),
            "test_table",
            client,
            distance_strategy=DistanceStrategy.JACCARD,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, Db2DistanceStrategy.EUCLIDEAN_DISTANCE),
        (
            {"distance_strategy": DistanceStrategy.DOT_PRODUCT},
            Db2DistanceStrategy.DOT_PRODUCT,
        ),
    ],
)
def test_from_texts_distance_strategy(
    kwargs: dict[str, Any], expected: Db2DistanceStrategy
) -> None:
    db2vs = DB2VS.from_texts(
        ["a"], DeterministicFakeEmbedding(size=4), client=MagicMock(), **kwargs
    )

    assert db2vs.distance_strategy is expected


def test_from_texts_invalid_strategy_does_not_drop_the_table() -> None:
    client = MagicMock()

    with pytest.raises(ValueError, match="Unsupported distance strategy"):
        DB2VS.from_texts(
            ["a"],
            DeterministicFakeEmbedding(size=4),
            client=client,
            distance_strategy="NOPE",
        )

    assert client.mock_calls == []


# ---------------------------------------------------------------------------
# identifiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("vidx", '"VIDX"'),
        ("app.vidx", '"APP"."VIDX"'),
        ('"My Index"', '"My Index"'),
        ('app."a.b"', '"APP"."a.b"'),
        ('"a""b"', '"a""b"'),
    ],
)
def test_names_follow_db2_identifier_rules(name: str, expected: str) -> None:
    assert _quote_name(*_parse_name(name)) == expected


@pytest.mark.parametrize(
    "name",
    ["", "   ", '""', "a.", ".a", "a..b", "a.b.c", "two words", "x; DROP TABLE t"],
)
def test_invalid_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid Db2 identifier"):
        _parse_name(name)


# ---------------------------------------------------------------------------
# drop_index
# ---------------------------------------------------------------------------


def test_drop_index_drops_and_commits() -> None:
    client = MagicMock()

    drop_index(client, "app.vidx1")

    assert _executed(client) == ['DROP INDEX "APP"."VIDX1"']
    client.commit.assert_called_once()


def test_drop_index_ignores_missing_index() -> None:
    client = MagicMock()
    client.cursor.return_value.execute.side_effect = Exception("SQL0204N undefined")

    drop_index(client, "nonexistent")

    client.cursor.return_value.close.assert_called_once()


def test_drop_index_raises_other_errors() -> None:
    client = MagicMock()
    client.cursor.return_value.execute.side_effect = Exception("SQL0551N no auth")

    with pytest.raises(RuntimeError, match="SQL0551N"):
        drop_index(client, "vidx1")


# ---------------------------------------------------------------------------
# create_index
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "keyword"),
    [
        (Db2DistanceStrategy.EUCLIDEAN_DISTANCE, "EUCLIDEAN"),
        (Db2DistanceStrategy.EUCLIDEAN_SQUARED, "EUCLIDEAN_SQUARED"),
        (Db2DistanceStrategy.COSINE, "COSINE"),
    ],
)
def test_create_index_ddl_and_statistics(
    strategy: Db2DistanceStrategy, keyword: str
) -> None:
    db2vs, client = _make_db2vs(distance_strategy=strategy)
    _catalog(client)

    db2vs.create_index("vidx1")

    assert _ddl(client) == [
        (
            'CREATE VECTOR INDEX "APP"."VIDX1" ON "APP"."TEST_TABLE" (embedding) '
            f"WITH DISTANCE {keyword}"
        )
    ]
    client.cursor.return_value.execute.assert_called_with(
        "CALL SYSPROC.ADMIN_CMD(?)",
        (
            (
                'RUNSTATS ON TABLE "APP"."TEST_TABLE" '
                "WITH DISTRIBUTION AND DETAILED INDEXES ALL"
            ),
        ),
    )


def test_create_index_build_options() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client)

    db2vs.create_index("vidx1", parallel=8, neighbors=64, ef_construction=100)

    assert _ddl(client)[0].endswith(
        " BUILD_PARALLELISM 8 MAX_NODE_DEGREE 64 BUILD_LIST_SIZE 100"
    )


@pytest.mark.parametrize("option", ["parallel", "neighbors", "ef_construction"])
@pytest.mark.parametrize("value", [0, -1, True, "8; DROP TABLE t"])
def test_create_index_rejects_invalid_build_options(
    option: str,
    value: Any,  # noqa: ANN401
) -> None:
    db2vs, client = _make_db2vs()

    with pytest.raises(ValueError, match="positive integer"):
        db2vs.create_index("vidx1", **{option: value})

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "strategy",
    [
        Db2DistanceStrategy.DOT_PRODUCT,
        Db2DistanceStrategy.HAMMING,
        Db2DistanceStrategy.MANHATTAN,
    ],
)
def test_create_index_rejects_non_indexable_strategy(
    strategy: Db2DistanceStrategy,
) -> None:
    db2vs, client = _make_db2vs(distance_strategy=strategy)

    with pytest.raises(ValueError, match="cannot be used"):
        db2vs.create_index("vidx1")

    assert client.mock_calls == []


def test_create_index_rejects_invalid_if_exists() -> None:
    db2vs, client = _make_db2vs()

    with pytest.raises(ValueError, match="if_exists"):
        db2vs.create_index("vidx1", if_exists="overwrite")  # type: ignore[arg-type]

    assert client.mock_calls == []


def test_create_index_existing_index_raises_by_default() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client, ("APP", "TEST_TABLE"))

    with pytest.raises(ValueError, match="already exists"):
        db2vs.create_index("vidx1")

    assert _ddl(client) == []


def test_create_index_if_exists_skip() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client, ("APP", "TEST_TABLE"))

    db2vs.create_index("vidx1", if_exists="skip")

    assert _ddl(client) == []


def test_create_index_if_exists_replace_is_one_transaction() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client, ("APP", "TEST_TABLE"))
    commits_before_create: list[int] = []

    def record(sql: str, *_: Any) -> None:
        if sql.startswith("CREATE"):
            commits_before_create.append(client.commit.call_count)

    client.cursor.return_value.execute.side_effect = record

    db2vs.create_index("vidx1", if_exists="replace")

    assert [sql.split()[0] for sql in _ddl(client)] == ["DROP", "CREATE"]
    assert commits_before_create == [0]


def test_create_index_failure_rolls_back() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client, ("APP", "TEST_TABLE"))

    def fail_on_create(sql: str, *_: Any) -> None:
        if sql.startswith("CREATE"):
            msg = "SQL0101N too complex"
            raise Exception(msg)  # noqa: TRY002

    client.cursor.return_value.execute.side_effect = fail_on_create

    with pytest.raises(RuntimeError, match="SQL0101N"):
        db2vs.create_index("vidx1", if_exists="replace")

    client.rollback.assert_called_once()
    client.commit.assert_not_called()


@pytest.mark.parametrize("if_exists", ["error", "skip", "replace"])
def test_create_index_name_used_by_another_table(
    if_exists: Literal["error", "skip", "replace"],
) -> None:
    db2vs, client = _make_db2vs()
    _catalog(client, ("APP", "OTHER_TABLE"))

    with pytest.raises(ValueError, match=r"already used .* APP\.OTHER_TABLE"):
        db2vs.create_index("vidx1", if_exists=if_exists)

    assert _ddl(client) == []


def test_create_index_explains_the_page_size_limit() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client)

    def fail_on_create(sql: str, *_: Any) -> None:
        if sql.startswith("CREATE"):
            msg = "SQL0614N combined length of the specified columns is too long"
            raise Exception(msg)  # noqa: TRY002

    client.cursor.return_value.execute.side_effect = fail_on_create

    with pytest.raises(ValueError, match="tablespace"):
        db2vs.create_index("vidx1")

    client.rollback.assert_called_once()


@pytest.mark.parametrize(
    ("db2_error", "expected"),
    [
        ('SQL0551N CREATE TABLE. Object: "SYSIBM.AGT26"', "DT498216"),
        ('SQL0551N CREATE INDEX. Object: "APP.TEST_TABLE"', "Unexpected error"),
    ],
)
def test_create_index_privilege_errors(db2_error: str, expected: str) -> None:
    db2vs, client = _make_db2vs()
    _catalog(client)

    def fail_on_create(sql: str, *_: Any) -> None:
        if sql.startswith("CREATE"):
            raise Exception(db2_error)  # noqa: TRY002

    client.cursor.return_value.execute.side_effect = fail_on_create

    with pytest.raises(RuntimeError, match=expected):
        db2vs.create_index("vidx1")


@pytest.mark.parametrize(
    ("tablespace", "suffix"),
    [(None, "FLOAT32))"), ("ts32k", 'FLOAT32)) IN "TS32K"')],
)
def test_table_is_created_in_the_tablespace(
    tablespace: str | None, suffix: str
) -> None:
    client = MagicMock()
    cursor = client.cursor.return_value
    cursor.execute.side_effect = [Exception("SQL0204N"), None, None]

    DB2VS(
        DeterministicFakeEmbedding(size=4),
        "test_table",
        client,
        tablespace=tablespace,
    )

    ddl = _executed(client)[1]
    assert ddl.startswith("CREATE TABLE")
    assert ddl.endswith(suffix)


def test_create_index_survives_runstats_failure() -> None:
    db2vs, client = _make_db2vs()
    _catalog(client)

    def fail_on_runstats(sql: str, *_: Any) -> None:
        if sql.startswith("CALL"):
            msg = "SQL2310N"
            raise Exception(msg)  # noqa: TRY002

    client.cursor.return_value.execute.side_effect = fail_on_runstats

    db2vs.create_index("vidx1")

    assert len(_ddl(client)) == 1


# ---------------------------------------------------------------------------
# approximate search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "search",
    [DB2VS.similarity_search, DB2VS.max_marginal_relevance_search],
)
@pytest.mark.parametrize("approximate", [False, True])
def test_search_uses_approx_only_when_requested(
    search: Callable[..., object], *, approximate: bool
) -> None:
    db2vs, client = _make_db2vs(approximate_search=approximate)
    client.cursor.return_value.fetchall.return_value = []

    search(db2vs, "query", k=3)

    sql = _executed(client)[-1]
    assert ("FETCH APPROX FIRST" in sql) is approximate
    assert ("WHERE embedding IS NOT NULL" in sql) is approximate
