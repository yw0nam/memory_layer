# ADR-0018: A read-only SQL tool over a dedicated database role

## Status

Accepted; makes the `messages` lifecycle timestamps readable through `query_sql`, an exception to
the response rule of [ADR-0002](0002-messages-addressed-once-claimed-lane.md).

## Context

The dedicated tools answer single reads: a note by id, a session page, the decisions of one
scope. Counts, joins, and consistency checks across tables (how many notes carry a tag, which
handoffs are still pending per scope, whether a session was uploaded twice) have no tool, and an
agent cannot reach the database directly.

## Decision

- `query_sql(sql)` is an MCP tool backed by `POST /sql`. The tool goes through the REST API like
  every other tool, so the REST API stays the single backend.
- The route runs one statement per call as the login role `memory_ro`, on its own connection,
  inside a read-only transaction. Rows come from one fetch of at most 201 rows; a reply holds at
  most 200 rows and 50,000 characters, and `truncated` is true when rows were left out.
- The database enforces the access, not the application: `memory_ro` has
  `default_transaction_read_only = on`, `statement_timeout = '5s'`, a `search_path` of the
  `memory` schema and `public`, no inheritance, no role memberships, and only these grants:
  - `SELECT` on `memory_chunks`, `decisions`, `namespaces`, and `session_events`;
  - `SELECT` on every column of `messages` except `content`, `sender_key`, and `idempotency_key`;
  - nothing on `api_keys`.
  The application adds a 6-second deadline that closes the connection.
- `ensure_schema` creates `memory_ro` when it is missing and resets it on every run: its
  attributes, its settings, a revoke of every role membership it holds and of every table
  privilege in the schema, then the grants above. A role that gained privileges by hand returns
  to exactly these. `ensure_schema` sets no password.
- The password of `memory_ro` lives only in the API process memory. The SQL feature generates it
  when the process starts, and the API sets it on the role, quoted by Postgres, before each SQL
  call. Other processes that run `ensure_schema` never change it. No secret for the role is
  stored on disk or in `.env`.
- No existing tool is replaced.

## Consequences

- SQL is not author-scoped. It reads every author's notes, decisions, and session records. This
  is consistent with [ADR-0014](0014-one-kind-of-key-the-server-grants-nothing-beyond-authentication.md)
  (a key grants nothing beyond authentication) and
  [ADR-0015](0015-author-declared-by-the-client-header-and-default-read-scope.md) (the author
  scope is a default, not a boundary).
- `session_events` is readable across authors, secrets in transcripts included. The author
  header already reaches any author's record
  ([ADR-0017](0017-the-session-record-lane.md)); the tool adds bulk access, not new access.
- `messages.content` stays unreadable, so a message is still delivered only by its claim
  ([ADR-0002](0002-messages-addressed-once-claimed-lane.md)). `sender_key` and
  `idempotency_key` stay unreadable. The lifecycle timestamps are readable, because finding
  pending rows needs them. The exact size of a message body is not available.
- `api_keys` is never readable.
