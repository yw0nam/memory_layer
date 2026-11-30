"""Integration tests for the read-only SQL route against the throwaway Postgres.

`ensure_schema` creates the `memory_ro` role with this process's generated password; every
query here runs through that role, never the owner.
"""

from __future__ import annotations

import asyncio
import time

import asyncpg
import pytest
from starlette.testclient import TestClient

from memory_base.core.config import PG_SCHEMA, db_url
from memory_base.core.schema import RO_PASSWORD, ensure_schema
from memory_base.serve import api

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
                "ALTER ROLE memory_ro CREATEDB"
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
            return tables, columns, createdb
        finally:
            await conn.close()

    tables, columns, createdb = asyncio.run(_run())
    assert {tuple(row) for row in tables} == {
        ("memory_chunks", "SELECT"),
        ("decisions", "SELECT"),
        ("namespaces", "SELECT"),
        ("session_events", "SELECT"),
    }
    assert {tuple(row) for row in columns} == {(name, "SELECT") for name in MESSAGE_COLUMNS}
    assert createdb is False


def test_the_role_logs_in_with_the_process_password_only():
    async def _login(password):
        conn = await asyncpg.connect(db_url(), user="memory_ro", password=password)
        try:
            return await conn.fetchval("SELECT current_user")
        finally:
            await conn.close()

    async def _run():
        owner = await asyncpg.connect(db_url())
        try:
            await ensure_schema(owner)
        finally:
            await owner.close()
        assert await _login(RO_PASSWORD) == "memory_ro"
        with pytest.raises(asyncpg.InvalidPasswordError):
            await _login("not-" + RO_PASSWORD)

    asyncio.run(_run())
