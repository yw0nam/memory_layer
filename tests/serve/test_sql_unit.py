"""Unit tests for the read-only SQL feature (memory_base.serve.sql).

No DB: the route's validation and error mapping run with `run_readonly` faked, the
reply shaping runs on literal rows, and the tool runs against a MockTransport.
"""

from __future__ import annotations

import asyncio
import json

import asyncpg
import httpx
import pytest
from starlette.responses import JSONResponse
from starlette.testclient import TestClient

from memory_base.serve import api, sql
from memory_base.serve.common import rest_client

client = TestClient(api.app, headers={"X-API-Key": "test-key", "X-Author": "claude-code"})


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("DB_RO_PASSWORD", "unit-test-password")

    async def unreachable(text):
        raise AssertionError("the database must not be reached")

    monkeypatch.setattr(sql, "run_readonly", unreachable)


def test_an_unknown_field_is_refused(configured):
    response = client.post("/sql", json={"sql": "SELECT 1", "limit": 5})
    assert response.status_code == 400
    assert response.json() == {"error": "unknown field(s): limit"}


@pytest.mark.parametrize("value", ["   ", "", 5, None])
def test_a_blank_or_non_string_sql_is_refused(configured, value):
    response = client.post("/sql", json={"sql": value})
    assert response.status_code == 400
    assert "sql" in response.json()["error"]


def test_a_postgres_error_comes_back_as_400_with_its_message(configured, monkeypatch):
    async def failing(text):
        raise asyncpg.UndefinedTableError('relation "nope" does not exist')

    monkeypatch.setattr(sql, "run_readonly", failing)
    response = client.post("/sql", json={"sql": "SELECT * FROM nope"})
    assert response.status_code == 400
    assert response.json() == {"error": 'relation "nope" does not exist'}


def test_the_route_answers_503_when_the_role_password_is_unset(monkeypatch):
    monkeypatch.delenv("DB_RO_PASSWORD", raising=False)
    response = client.post("/sql", json={"sql": "SELECT 1"})
    assert response.status_code == 503
    assert response.json() == {"error": "query_sql is not configured: set DB_RO_PASSWORD"}


def _rendered(reply) -> str:
    return JSONResponse(reply).body.decode()


def test_wide_rows_are_dropped_to_fit_the_reply_cap():
    rows = [[i, "x" * 1000] for i in range(120)]
    reply = sql.build_reply(["id", "body"], rows)
    assert reply["truncated"] is True
    assert 0 < len(reply["rows"]) < 120
    assert reply["rows"][0] == [0, "x" * 1000]
    assert len(_rendered(reply)) <= 50_000


def test_a_single_row_wider_than_the_cap_is_refused_naming_the_limit():
    with pytest.raises(ValueError, match="50,000"):
        sql.build_reply(["body"], [["x" * 60_000]])


def test_nan_and_infinity_serialize_as_strings():
    reply = sql.build_reply(["a", "b", "c"], [[float("nan"), float("inf"), 1.5]])
    assert reply == {"columns": ["a", "b", "c"], "rows": [["nan", "inf", 1.5]], "truncated": False}
    assert len(_rendered(reply)) <= 50_000


def test_more_than_200_rows_are_cut_to_200_and_marked_truncated():
    reply = sql.build_reply(["n"], [[i] for i in range(201)])
    assert len(reply["rows"]) == 200 and reply["truncated"] is True


def test_query_sql_posts_the_statement_to_the_sql_route(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(method=request.method, path=request.url.path)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"columns": [], "rows": [], "truncated": False})

    monkeypatch.setattr(
        rest_client,
        "client",
        lambda: httpx.AsyncClient(
            base_url=rest_client.REST_URL, transport=httpx.MockTransport(handler)
        ),
    )
    asyncio.run(sql.query_sql("SELECT 1"))
    assert captured == {"method": "POST", "path": "/sql", "body": {"sql": "SELECT 1"}}
