# ADR-0002: Messages are a non-retrieval lane, addressed and claimed once

## Status

Accepted; the note content gate that defines the lane is superseded by ADR-0007

Access statements superseded by ADR-0014.

The lifecycle timestamps are readable through `query_sql`, an exception to the response rule
recorded in [ADR-0018](0018-a-read-only-sql-tool-over-a-dedicated-role.md).

The MCP instructions it names as drawing the message/note line are removed by
[ADR-0019](0019-no-server-instructions.md).

## Context

The note content gate refuses progress reports, tracker-artefact restatements, and
file descriptions — correctly, because embedding them diluted retrieval. But the gate
only says *not here*. Two kinds of genuinely useful traffic had nowhere to go: a
one-time signal for another session ("the staging DB was re-seeded, re-run anything
that cached row counts"), and the state a session wants to leave for whoever continues
its work in the same scope. Similarity search is the wrong read path for both — "what
was I in the middle of" is answered by address, not by ranking a new prompt against
stored text.

## Decision

Agent-authored messages live in a separate `messages` table: written without an
embedding call, never content-gated, and invisible to every search path. The write side renders a validated field set into
canonical Markdown (`# Subject`, `## Status`, `## Result`, optional `## Next`,
`## Verification`, `## References`), blockquoting every line of user-controlled text so
nothing escapes the skeleton, and rejects instead of truncating past 16 KiB.

- The namespace is the access boundary; a message names its purpose (`message` for a
  namespace-wide signal, `handoff` when it carries a portable scope:
  `repo:<normalized-origin>` or `project:<organization>/<project>`).
- A subject is stored with its normalized key (NFKC, trim, whitespace collapse,
  casefold) so any spelling variant addresses the same snapshot chain. A new handoff
  snapshot atomically terminalizes older undelivered snapshots of the same
  namespace+scope+subject_key.
- Delivery is at-most-once: a claim is a single conditional UPDATE on the lifecycle
  timestamps, so the database decides the winner by commit order. There is no lease,
  ack, or re-read. Cancel and expiry are the other terminal transitions, and the
  admin purge deletes delivered, cancelled, superseded, and expired rows — no
  scheduler and no new sweep.
- Retention: a general message expires after `MESSAGE_TTL_DAYS` unless its sender
  gives an earlier `expires_at`. A completed handoff expires 3 days after it is sent
  unless its sender gives an `expires_at` (at most 30 days out). An in_progress or
  blocked handoff has no expiry unless its sender gives one; it stays pending until it
  is claimed, superseded by a newer snapshot of its subject, or cancelled.
- Responses expose the report status (`info`, `in_progress`, `blocked`, `completed`)
  and never the lifecycle timestamps or key identities; a 200 claim or cancel response
  itself proves the transition.

Selective storage is unchanged: a message is a short, deliberately authored, distilled
signal — not transcript capture — and the note gate's refusal is what defines the lane.

## Consequences

- The REST surface grows by `/messages` routes and the MCP server by four thin proxy
  tools; retrieval code is untouched.
- Namespace deletion counts messages as content, so a namespace cannot be dropped out
  from under undelivered signals.
- A message cannot carry durable knowledge: a general message expires, a handoff is
  consumed by its claim, and the MCP instructions draw the line explicitly.
