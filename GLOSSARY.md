# Memory Base

A retrieval layer whose memory is distilled content. Agents write memories through a
validating tool. Every consumer reads back through one REST API.

## Language

### Stored content

**Chunk**:
The unit of storage and retrieval — one embedded, independently searchable piece of content.
_Avoid_: record, entry, item

**Note**:
An agent-authored memory, distilled by the agent before it arrives rather than extracted from a file. A note's title is its first line: a save refuses one over 160 chars, and a stored note's longer first line is cut there.
_Avoid_: memo, observation

**Kind**:
The label a note carries: `personal` (the user: their life, their day, and moments with the agent) or `work` (knowledge of the work), chosen by the agent when it calls `save_memory`; it narrows search and listing and never decides whether the note is stored.
_Avoid_: track, lane, category, type

**Message**:
An agent-authored, addressed one-time signal, stored as canonical Markdown in `messages`,
listed while pending and consumed by claiming — never embedded, never returned by search. Operational state with
a report status (`info`), distinct from a note's durable knowledge.
_Avoid_: notification, inbox item, chat message

**Handoff**:
A message snapshotting the state of a stretch of work, addressed to a portable scope
(`repo:<origin>` or `project:<organization>/<project>`) instead of a namespace. Carries
a report status (`in_progress`, `blocked`, or `completed`); a new snapshot of the same
subject supersedes the pending one. A `completed` handoff expires 3 days after it is
sent; an `in_progress` or `blocked` one has no expiry. Either way its sender may give an
`expires_at`, and it stays pending until claimed, superseded, cancelled, or expired.
_Avoid_: session summary, progress note, status report

**Claim**:
The at-most-once delivery of a pending message: exactly one claimer wins, and the
loser is refused. Terminal — a claimed message is never delivered again.
_Avoid_: pop, read receipt, acknowledge

**Decision**:
A numbered record of a choice the owner made about a repository, kept in the decision lane
as `D-N` per repository and author: title, decision, why (the reason and the rejected
alternatives), links, and the decided date. Written, superseded, or retired only when the
owner asks; a retired or superseded decision stays as history. Never a note, and never
returned by note search.
_Avoid_: note, ADR, ticket, memo

**Session record**:
The verbatim Claude Code transcript of one author's main sessions, uploaded by the plugin and stored as session events. Read on demand only: by its author through `list_sessions`, `read_session`, and `search_transcript`, and across authors through `query_sql` ([ADR-0018](docs/adr/0018-a-read-only-sql-tool-over-a-dedicated-role.md)); never embedded, never ranked, never part of note search or recall, and not memory.
_Avoid_: transcript archive, chat log, history, summary

**Session event**:
One row of a session record: a user or assistant text block, a tool call, or a tool result, numbered by `seq` within its session. Text is cut at 64,000 characters and tool input or results at 2,000, with a `[cut, N chars]` marker.
_Avoid_: message, chunk, log line

### Organization

**Namespace**:
A registered label that partitions memories for filtering; nothing in it is private.
_Avoid_: tenant, workspace, bucket, collection

**Author**:
The slug a client declares in the `X-Author` header: the attribution of everything the
client writes and the default scope of its note reads — a note read returns that author's
own notes and the shared notes unless the read names an author. Shape is checked; it
grants nothing beyond that. The dedicated tools read its decisions and session record for it
alone; `query_sql` reads every author's
([ADR-0018](docs/adr/0018-a-read-only-sql-tool-over-a-dedicated-role.md)).
_Avoid_: agent id, profile name, owner

**Shared**:
A note flag, set at creation, that puts the note in every author's default read scope; the
note stays attributed to the writer.
_Avoid_: public, global

**Tag**:
An author-supplied label on a note, used to narrow retrieval. Not a boundary.
_Avoid_: label, category, topic

**Supersede**:
To replace a note with a newer one, archiving the old rather than deleting it. Superseded notes stay retrievable on request.
_Avoid_: overwrite, replace, delete, revoke

**Lineage fields**:
Note metadata that links a note to the note that replaced it: `supersedes` and `replaced_by` from a supersede save, and `archived_by` on an archived note.
_Avoid_: history, provenance, links

**Distilled**:
Reduced to its worth-keeping form by the writer before storage. The server stores a note without a content gate; distillation is the writer's job, guided by the tool description and the server instructions.
_Avoid_: summarized, cleaned, processed
