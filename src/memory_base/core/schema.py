"""Public database schema setup for notes, messages, namespaces, keys, decisions, session
events, and the read-only `memory_ro` role."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from urllib.parse import unquote, urlsplit

import asyncpg

from memory_base.core.config import EMB_DIM, PG_SCHEMA, db_url


async def ensure_schema(conn: asyncpg.Connection) -> None:
    """Create the memory storage schema objects when they do not exist."""
    schema = f'"{PG_SCHEMA}"'
    await conn.execute(
        f"""
        CREATE SCHEMA IF NOT EXISTS {schema};
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS {schema}.memory_chunks (
          id text PRIMARY KEY, source_type text NOT NULL, source_ref text NOT NULL,
          chunk_kind text NOT NULL, session_id text NOT NULL, content_raw text NOT NULL,
          distilled text, embedding halfvec({EMB_DIM}) NOT NULL,
          ts_last_active double precision NOT NULL,
          metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
          archived_at double precision,
          namespace text NOT NULL DEFAULT 'default',
          occurred_at double precision
        );
        CREATE EXTENSION IF NOT EXISTS pg_textsearch;
        CREATE INDEX IF NOT EXISTS memory_chunks_bm25 ON {schema}.memory_chunks
          USING bm25(content_raw) WITH (text_config='english');
        CREATE INDEX IF NOT EXISTS memory_chunks__vec ON {schema}.memory_chunks
          USING hnsw (embedding halfvec_cosine_ops);
        CREATE INDEX IF NOT EXISTS memory_chunks__session ON {schema}.memory_chunks (session_id);
        CREATE INDEX IF NOT EXISTS memory_chunks__tags ON {schema}.memory_chunks
          USING GIN ((metadata->'tags'));
        CREATE INDEX IF NOT EXISTS memory_chunks__namespace ON {schema}.memory_chunks (namespace);
        CREATE TABLE IF NOT EXISTS {schema}.messages (
          id uuid PRIMARY KEY,
          namespace text NOT NULL,
          purpose text NOT NULL CHECK (purpose IN ('message', 'handoff')),
          scope text,
          subject text NOT NULL,
          subject_key text NOT NULL,
          status text NOT NULL CHECK (status IN ('info', 'in_progress', 'blocked', 'completed')),
          content text NOT NULL,
          author text NOT NULL,
          sender_key text NOT NULL,
          idempotency_key text,
          created_at timestamptz NOT NULL,
          claimed_at timestamptz,
          cancelled_at timestamptz,
          superseded_at timestamptz,
          expires_at timestamptz,
          CHECK (purpose <> 'handoff' OR scope IS NOT NULL),
          CHECK (purpose <> 'message' OR scope IS NULL)
        );
        CREATE INDEX IF NOT EXISTS messages__pending
          ON {schema}.messages (namespace, purpose, subject_key, created_at DESC, id DESC)
          WHERE claimed_at IS NULL AND cancelled_at IS NULL AND superseded_at IS NULL;
        CREATE UNIQUE INDEX IF NOT EXISTS messages__idempotency
          ON {schema}.messages (sender_key, idempotency_key)
          WHERE idempotency_key IS NOT NULL;
        CREATE TABLE IF NOT EXISTS {schema}.namespaces (
          name text PRIMARY KEY,
          created_at double precision NOT NULL
        );
        INSERT INTO {schema}.namespaces (name, created_at) VALUES ('default', 0)
          ON CONFLICT (name) DO NOTHING;
        CREATE TABLE IF NOT EXISTS {schema}.api_keys (
          key_hash text PRIMARY KEY,
          label text NOT NULL,
          created_at timestamptz NOT NULL DEFAULT now(),
          revoked_at timestamptz
        );
        CREATE TABLE IF NOT EXISTS {schema}.decisions (
          scope text NOT NULL CHECK (scope LIKE 'repo:%'),
          author text NOT NULL,
          number integer NOT NULL,
          title text NOT NULL,
          decision text NOT NULL,
          why text,
          links jsonb NOT NULL DEFAULT '[]',
          decided_on date NOT NULL,
          status text NOT NULL CHECK (status IN ('active', 'superseded', 'retired')),
          superseded_by integer,
          retired_reason text,
          created_at timestamptz NOT NULL,
          PRIMARY KEY (scope, author, number)
        );
        CREATE EXTENSION IF NOT EXISTS pg_trgm;
        CREATE TABLE IF NOT EXISTS {schema}.session_events (
          id uuid NOT NULL,
          author text NOT NULL,
          session_id text NOT NULL,
          seq integer NOT NULL,
          role text NOT NULL CHECK (role IN ('user', 'assistant', 'tool_call', 'tool_result')),
          content text NOT NULL,
          tool_name text,
          tool_use_id text,
          event_at timestamptz NOT NULL,
          repo text,
          host text NOT NULL,
          cwd text NOT NULL,
          created_at timestamptz NOT NULL DEFAULT now(),
          PRIMARY KEY (author, id),
          UNIQUE (author, session_id, seq)
        );
        CREATE INDEX IF NOT EXISTS session_events__author_event_at
          ON {schema}.session_events (author, event_at DESC);
        CREATE INDEX IF NOT EXISTS session_events__content_trgm
          ON {schema}.session_events USING GIN (content gin_trgm_ops);
        """
    )
    await _ensure_readonly_role(conn, schema)


def ro_password() -> str | None:
    """The `memory_ro` password: an HMAC of the owner's DB_URL password; None when it has none."""
    owner_password = urlsplit(db_url()).password
    if not owner_password:
        return None
    return hmac.new(unquote(owner_password).encode(), b"memory_ro", hashlib.sha256).hexdigest()


async def _ensure_readonly_role(conn: asyncpg.Connection, schema: str) -> None:
    """Create or reset `memory_ro` to exactly the read grants query_sql relies on."""
    await conn.execute(
        """
        DO $$ DECLARE m record; BEGIN
          IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'memory_ro') THEN
            CREATE ROLE memory_ro LOGIN;
          END IF;
          FOR m IN SELECT a.roleid::regrole::text AS role, a.grantor::regrole::text AS grantor
            FROM pg_auth_members a WHERE a.member = 'memory_ro'::regrole
          LOOP
            EXECUTE format('REVOKE %s FROM memory_ro GRANTED BY %s', m.role, m.grantor);
          END LOOP;
          EXECUTE format('ALTER ROLE memory_ro IN DATABASE %I RESET ALL', current_database());
        END $$;
        """
    )
    # Every process derives the same password; one without an owner password leaves it alone.
    if (password := ro_password()) is not None:
        await conn.execute(
            await conn.fetchval(
                "SELECT format('ALTER ROLE memory_ro PASSWORD %L', $1::text)", password
            )
        )
    await conn.execute(
        f"""
        ALTER ROLE memory_ro LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT
          NOREPLICATION NOBYPASSRLS;
        ALTER ROLE memory_ro RESET ALL;
        ALTER ROLE memory_ro SET default_transaction_read_only = on;
        ALTER ROLE memory_ro SET statement_timeout = '5s';
        ALTER ROLE memory_ro SET search_path = {schema}, public;
        REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM memory_ro;
        REVOKE ALL ON SCHEMA {schema} FROM memory_ro;
        GRANT USAGE ON SCHEMA {schema} TO memory_ro;
        GRANT SELECT ON {schema}.memory_chunks, {schema}.decisions, {schema}.namespaces,
          {schema}.session_events TO memory_ro;
        GRANT SELECT (id, namespace, purpose, scope, subject, subject_key, status, author,
          created_at, claimed_at, cancelled_at, superseded_at, expires_at)
          ON {schema}.messages TO memory_ro;
        """
    )


_schema_once_lock = asyncio.Lock()
_prepared_schemas: set[str] = set()


async def ensure_schema_once(conn: asyncpg.Connection) -> None:
    """Run ensure_schema once per process for the current schema, coalescing concurrent callers."""
    schema_name = PG_SCHEMA
    if schema_name in _prepared_schemas:
        return
    async with _schema_once_lock:
        if schema_name in _prepared_schemas:
            return
        await ensure_schema(conn)
        _prepared_schemas.add(schema_name)
