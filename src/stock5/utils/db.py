"""PostgreSQL access: bulk reads into polars (connectorx if available, COPY-CSV
fallback) and psycopg writes for q5_* tables."""

from __future__ import annotations

import io
from contextlib import contextmanager
from typing import Any, Iterator

import polars as pl
import psycopg
from loguru import logger

from stock5.config import get_settings

try:
    import connectorx  # noqa: F401

    _HAS_CX = True
except ImportError:
    _HAS_CX = False


def read_sql(query: str, schema_overrides: dict | None = None) -> pl.DataFrame:
    """Run a read-only query and return a polars DataFrame."""
    settings = get_settings()
    if _HAS_CX:
        return pl.read_database_uri(query, settings.pg_uri, engine="connectorx")
    # Fallback: COPY ... TO STDOUT as CSV, parse with polars (fast enough for sync).
    buf = io.BytesIO()
    with psycopg.connect(settings.pg_conninfo) as conn, conn.cursor() as cur:
        with cur.copy(f"COPY ({query}) TO STDOUT WITH (FORMAT csv, HEADER true)") as copy:
            for chunk in copy:
                buf.write(chunk)
    buf.seek(0)
    if buf.getbuffer().nbytes == 0:
        return pl.DataFrame()
    return pl.read_csv(buf, schema_overrides=schema_overrides, infer_schema_length=10000)


@contextmanager
def pg_conn() -> Iterator[psycopg.Connection]:
    with psycopg.connect(get_settings().pg_conninfo) as conn:
        yield conn


def execute(sql: str, params: tuple | None = None) -> None:
    with pg_conn() as conn:
        conn.execute(sql, params)
        conn.commit()


def executemany(sql: str, rows: list[tuple]) -> None:
    if not rows:
        return
    with pg_conn() as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)
        conn.commit()


def fetch_all(sql: str, params: tuple | None = None) -> list[tuple]:
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def unique_key_columns(table: str) -> list[str] | None:
    """Columns of the table's narrowest unique index (used as dedupe keys),
    ignoring the surrogate 'id' primary key."""
    rows = fetch_all(
        """
        SELECT array_agg(a.attname ORDER BY x.ord) AS cols
        FROM pg_index i
        JOIN pg_class c ON c.oid = i.indrelid
        JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS x(attnum, ord) ON true
        JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = x.attnum
        WHERE c.relname = %s AND i.indisunique
        GROUP BY i.indexrelid
        """,
        (table,),
    )
    candidates = [list(r[0]) for r in rows if list(r[0]) != ["id"]]
    if not candidates:
        return None
    return min(candidates, key=len)


def table_columns(table: str) -> list[str]:
    rows = fetch_all(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s
        ORDER BY ordinal_position
        """,
        (table,),
    )
    if not rows:
        raise ValueError(f"table not found: {table}")
    return [r[0] for r in rows]


def log_query_plan(query: str) -> None:  # pragma: no cover - debug helper
    for row in fetch_all(f"EXPLAIN {query}"):
        logger.debug(row[0])


def upsert(table: str, df: pl.DataFrame, key_cols: list[str]) -> int:
    """Insert-or-update rows of df into a q5_* table."""
    if df.is_empty():
        return 0
    cols = df.columns
    col_list = ", ".join(cols)
    placeholders = ", ".join(["%s"] * len(cols))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key_cols)
    conflict = ", ".join(key_cols)
    sql = (
        f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) "
        f"ON CONFLICT ({conflict}) DO UPDATE SET {updates}"
    )
    rows: list[tuple[Any, ...]] = [tuple(r) for r in df.iter_rows()]
    executemany(sql, rows)
    return len(rows)
