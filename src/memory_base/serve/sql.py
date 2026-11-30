"""Read-only SQL over the `memory_ro` role: the POST /sql route and the query_sql MCP tool."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import asyncpg
from mcp.server.fastmcp import Context
from starlette.requests import Request
from starlette.responses import JSONResponse

from memory_base.core import db
from memory_base.core.config import db_url
from memory_base.core.schema import ensure_schema_once, ro_password
from memory_base.serve.common import rest_client
from memory_base.serve.common.http import error, json_body

MAX_ROWS = 200
REPLY_CHAR_LIMIT = 50_000
DEADLINE_SECONDS = 6
FETCH_BATCH = 20


def _cell(value: Any) -> Any:
    """A JSON-native value as is; anything else, NaN and ±Infinity included, as its str()."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_cell(item) for item in value]
    return str(value)


def _compact(value: Any) -> str:
    # Matches the JSONResponse rendering, so the cap measures what is sent.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_reply(columns: list[str], rows: list[Any]) -> dict[str, Any]:
    """The reply for fetched rows: at most MAX_ROWS rows and REPLY_CHAR_LIMIT chars in all."""
    truncated = len(rows) > MAX_ROWS
    kept: list[list[Any]] = []
    size = len(_compact({"columns": columns, "rows": [], "truncated": False}))
    for row in rows[:MAX_ROWS]:
        cells = [_cell(value) for value in row]
        size += len(_compact(cells)) + (1 if kept else 0)
        if size > REPLY_CHAR_LIMIT:
            if not kept:
                raise ValueError(
                    f"a single row exceeds the {REPLY_CHAR_LIMIT:,}-character reply limit"
                )
            truncated = True
            break
        kept.append(cells)
    return {"columns": columns, "rows": kept, "truncated": truncated}


async def _fetch(sql: str) -> dict[str, Any]:
    async with db.acquire() as owner:
        await ensure_schema_once(owner)
    conn = await asyncpg.connect(db_url(), user="memory_ro", password=ro_password())
    try:
        async with conn.transaction(readonly=True):
            stmt = await conn.prepare(sql)
            columns = [attribute.name for attribute in stmt.get_attributes()]
            cursor = await stmt.cursor()
            rows: list[Any] = []
            # shortcut: a single huge value is still loaded whole; bound column width in SQL if that ever matters.
            while True:
                wanted = min(FETCH_BATCH, MAX_ROWS + 1 - len(rows))
                batch = await cursor.fetch(wanted)
                rows.extend(batch)
                reply = build_reply(columns, rows)
                if reply["truncated"] or len(batch) < wanted:
                    break
    finally:
        conn.terminate()
    return reply


async def run_readonly(sql: str) -> dict[str, Any]:
    """Run one statement as `memory_ro` in a read-only transaction under the deadline."""
    try:
        return await asyncio.wait_for(_fetch(sql), DEADLINE_SECONDS)
    except TimeoutError:
        raise TimeoutError(f"query exceeded the {DEADLINE_SECONDS} s deadline") from None


async def sql_route(request: Request) -> JSONResponse:
    """Run one read-only statement and return its columns and rows."""
    try:
        body = await json_body(request)
    except Exception as exc:
        return error(f"invalid JSON body: {exc}")
    unknown = sorted(set(body) - {"sql"})
    if unknown:
        return error(f"unknown field(s): {', '.join(unknown)}")
    sql = body.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return error("sql must be a non-empty string")
    try:
        return JSONResponse(await run_readonly(sql))
    except TimeoutError as exc:
        return error(str(exc))
    except (OSError, asyncpg.PostgresConnectionError, asyncpg.CannotConnectNowError):
        return error("database unavailable", 503)
    except (
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        asyncpg.InternalClientError,
        OverflowError,
        ValueError,
    ) as exc:
        return error(str(exc))


async def query_sql(sql: str, ctx: Context | None = None) -> str:
    """Run one read-only SQL statement on the memory store.

    For counts, joins and checks the other tools cannot answer; prefer the dedicated tools
    for single reads. Limits: 5 s per statement, at most 200 rows and 50,000 characters
    per reply; `truncated` is true when rows were left out. Data writes, DDL and more than
    one statement are refused. The reply is compact JSON: {columns, rows, truncated}.

    Not author-scoped: it reads every author's notes and session records, secrets in
    transcripts included.

    Readable tables, in schema `memory` and reachable without the `memory.` prefix:
    - memory_chunks: notes are `source_type = 'agent_note'`; `content_raw` holds the text;
      `chunk_kind`; `metadata` jsonb holds `tags`, `author`, `shared` and lineage;
      `namespace`; `archived_at`; `ts_last_active` and `occurred_at` are epoch seconds.
    - decisions: scope, author, number, title, decision, why, links, decided_on, status,
      superseded_by, retired_reason, created_at.
    - messages: id, namespace, purpose, scope, subject, subject_key, status, author and
      the timestamps created_at, claimed_at, cancelled_at, superseded_at, expires_at; no
      content, sender_key or idempotency_key.
    - namespaces: name, created_at.
    - session_events: author, session_id, seq, role, content, tool_name, tool_use_id,
      event_at, repo, host, cwd.
    """
    reply = await rest_client.call(
        "POST", "/sql", json={"sql": sql}, headers=rest_client.auth_headers(ctx)
    )
    return _compact(reply)
