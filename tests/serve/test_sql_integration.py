"""Integration tests for the read-only SQL route against the throwaway Postgres.

`ensure_schema` creates the `memory_ro` role and the route sets its password before each call;
every query here runs through that role, never the owner.
"""

from __future__ import annotations

import asyncio
import time

import asyncpg
import pytest
from starlette.testclient import TestClient

from memory_base.core.config import PG_SCHEMA, db_url
from memory_base.core.schema import ensure_schema
from memory_base.serve import api, sql

pytestmark = pytest.mark.integration

client = TestClient(api.app, headers={"X-API-Key": "test-key", "X-Author": "claude-code"})
MESSAGE_COLUMNS = {
    "id",
    "namespace",
    "purpose",
    "scope",
    "subject",
    "subject_key",
    "status",
    "author",
    "created_at",
    "claimed_at",
    "cancelled_at",
    "superseded_at",
    "expires_at",
}


def _sql(text):
    return client.post("/sql", json={"sql": text})


def _refused(text):
    response = _sql(text)
    assert response.status_code == 400, response.text
    return response.json()["error"]


def test_a_count_returns_one_row():
    response = _sql(f"SELECT count(*) FROM {PG_SCHEMA}.memory_chunks")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["columns"] == ["count"] and body["truncated"] is False
    [[count]] = body["rows"]
    assert isinstance(count, int)


@pytest.mark.parametrize(
    "text",
    [
        "INSERT INTO memory.namespaces (name, created_at) VALUES ('sql-test', 0)",
        "UPDATE memory.namespaces SET created_at = 1",
        "DELETE FROM memory.namespaces",
        "CREATE TABLE memory.sql_test (id int)",
    ],
)
def test_writes_are_refused(text):
    _refused(text)


def test_api_keys_are_never_readable():
    assert "permission denied" in _refused("SELECT * FROM memory.api_keys")


@pytest.mark.parametrize("column", ["content", "sender_key", "idempotency_key"])
def test_the_withheld_message_columns_are_refused(column):
    assert "permission denied" in _refused(f"SELECT {column} FROM memory.messages")


def test_message_headers_are_readable():
    response = _sql("SELECT subject, status FROM memory.messages")
    assert response.status_code == 200, response.text
    assert response.json()["columns"] == ["subject", "status"]


def test_a_long_statement_is_cancelled_within_the_deadline():
    started = time.monotonic()
    error = _refused("SELECT pg_sleep(6)")
    elapsed = time.monotonic() - started
    print(f"pg_sleep(6) refused after {elapsed:.2f}s: {error}")
    assert "statement timeout" in error
    assert elapsed < 7


def test_more_than_200_rows_come_back_as_200_marked_truncated():
    response = _sql("SELECT generate_series(1, 300) AS n")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == [[n] for n in range(1, 201)] and body["truncated"] is True


def test_two_statements_are_refused():
    _refused("SELECT 1; SELECT 2")


@pytest.mark.parametrize("text", ["SET ROLE memory", "SELECT set_config('role', 'memory', false)"])
def test_the_role_cannot_take_another_role(text):
    assert 'permission denied to set role "memory"' in _refused(text)


def test_a_zero_row_query_returns_its_column_names():
    response = _sql("SELECT id, namespace FROM memory.memory_chunks WHERE false")
    assert response.status_code == 200, response.text
    assert response.json() == {"columns": ["id", "namespace"], "rows": [], "truncated": False}


def test_ensure_schema_resets_a_reused_role_to_exactly_the_read_grants():
    async def _run():
        conn = await asyncpg.connect(db_url())
        try:
            await conn.execute(
                f"GRANT INSERT ON {PG_SCHEMA}.memory_chunks TO memory_ro;"
                f"GRANT SELECT ON {PG_SCHEMA}.api_keys TO memory_ro;"
                f"GRANT SELECT (content) ON {PG_SCHEMA}.messages TO memory_ro;"
                "ALTER ROLE memory_ro CREATEDB;"
                "GRANT memory TO memory_ro"
            )
            await ensure_schema(conn)
            await ensure_schema(conn)
            tables = await conn.fetch(
                "SELECT table_name, privilege_type FROM information_schema.table_privileges"
                " WHERE grantee = 'memory_ro' AND table_schema = $1",
                PG_SCHEMA,
            )
            columns = await conn.fetch(
                "SELECT column_name, privilege_type FROM information_schema.column_privileges"
                " WHERE grantee = 'memory_ro' AND table_schema = $1 AND table_name = 'messages'",
                PG_SCHEMA,
            )
            createdb = await conn.fetchval(
                "SELECT rolcreatedb FROM pg_roles WHERE rolname = 'memory_ro'"
            )
            memberships = await conn.fetchval(
                "SELECT count(*) FROM pg_auth_members WHERE member = 'memory_ro'::regrole"
            )
            return tables, columns, createdb, memberships
        finally:
            await conn.close()

    tables, columns, createdb, memberships = asyncio.run(_run())
    assert {tuple(row) for row in tables} == {
        ("memory_chunks", "SELECT"),
        ("decisions", "SELECT"),
        ("namespaces", "SELECT"),
        ("session_events", "SELECT"),
    }
    assert {tuple(row) for row in columns} == {(name, "SELECT") for name in MESSAGE_COLUMNS}
    assert createdb is False
    assert memberships == 0


def _as_owner(run):
    async def _go():
        conn = await asyncpg.connect(db_url())
        try:
            return await run(conn)
        finally:
            await conn.close()

    return asyncio.run(_go())


async def _login(password):
    conn = await asyncpg.connect(db_url(), user="memory_ro", password=password)
    try:
        return await conn.fetchval("SELECT current_user")
    finally:
        await conn.close()


async def _set_password_then_ensure_schema(conn):
    await conn.execute("ALTER ROLE memory_ro PASSWORD 'set-elsewhere'")
    await ensure_schema(conn)


async def _ensure_schema_then_set_password(conn):
    await ensure_schema(conn)
    await conn.execute("ALTER ROLE memory_ro PASSWORD 'set-elsewhere'")


def test_ensure_schema_leaves_the_role_password_alone():
    _as_owner(_set_password_then_ensure_schema)
    assert asyncio.run(_login("set-elsewhere")) == "memory_ro"


def test_sql_still_works_after_another_process_changed_the_role():
    assert _sql("SELECT 1").status_code == 200
    _as_owner(_ensure_schema_then_set_password)
    response = _sql("SELECT 1")
    assert response.status_code == 200, response.text


def test_the_role_logs_in_with_the_api_password_only():
    assert _sql("SELECT 1").status_code == 200
    assert asyncio.run(_login(sql.RO_PASSWORD)) == "memory_ro"
    with pytest.raises(asyncpg.InvalidPasswordError):
        asyncio.run(_login("not-" + sql.RO_PASSWORD))


def test_tables_and_types_resolve_without_the_schema_prefix():
    response = _sql("SELECT count(*) AS n, '[1,2]'::halfvec AS v FROM memory_chunks")
    assert response.status_code == 200, response.text
    assert response.json()["columns"] == ["n", "v"]
