# memory-base plugin for Claude Code

A Claude Code plugin that connects a session to memory-base: the repo's handoffs and decision
titles at session start, the session record of each session's transcript, and the memory tools
over MCP.

## Install

```
/plugin marketplace add yw0nam/memory_layer
/plugin install memory-base@memory_layer
```

Enabling the plugin asks for its options. Change them later in `/config`.

| option | meaning | default |
|---|---|---|
| REST URL | the REST API the hooks call | `http://127.0.0.1:8010` |
| MCP URL | the MCP server (streamable HTTP) | `http://localhost:8765/mcp` |
| API key | this agent's key, sent as `X-API-Key`; held in the secure store | none |
| Author | the author slug this agent writes under and reads by default; sent as the `X-Author` header | `claude-code` |

The `connect-agent` skill walks through picking the author and minting a key for an agent.

## What the plugin provides

| part | file | when | does |
|---|---|---|---|
| SessionStart hook | `hooks/session_start.py` | start, resume, clear, compaction | prints one `<memory-context>` fence: the repo's open handoffs, a line counting its completed handoffs, the repository scope line, and the newest active decision titles; records the connection in `status.json` |
| Session record hook | `hooks/session_record.py` | Stop, SessionEnd, start (the start sweeps unfinished transcripts) | starts a detached uploader that posts the session's new transcript lines to `/session_events`; prints nothing |
| MCP server | `.mcp.json` | session | the memory tools, with the key and author from the plugin options as the `X-API-Key` and `X-Author` headers |
| `/memory-base:init` | `skills/init` | on demand | reports `status.json` and flags old hand-installed entries |
| `/memory-base:connect-agent` | `skills/connect-agent` | on demand | connects, changes, or disconnects an agent |
| `/memory-base:save-notes` | `skills/save-notes` | on request, before `/compact` | saves the session's lessons as notes, superseding stale ones; lists the owner's decisions as drafts |
| `/memory-base:send-handoff` | `skills/send-handoff` | on request, before `/compact` with work unfinished | sends the repository's work state and next steps, and cancels the caller's stale handoffs |
| `/memory-base:record-decision` | `skills/record-decision` | when the owner says to record, supersede, or retire | checks the active decisions, records each one and shows its D-number, or retires one |

Hooks are stdlib Python, fail open (exit 0), and run synchronously.

### SessionStart

The hook prints these blocks in order; a block with nothing to show is left out.

- **Handoffs.** Open handoffs of the repository from `GET /messages?purpose=handoff`: at most
  10 lines from the first 100 the server lists, each with its date, subject, status and id. Nothing
  is claimed. One line counts the completed handoffs among those 100.
- **Scope.** `Repository scope for decisions: repo:<host>/<path>`, from the `origin` remote.
- **Decisions.** The repository's active decisions from `GET /decisions` (200 fetched): titles
  only, the newest 10 as `D-<number> (<decided_on>) <title>`, then `and N more: list_decisions`
  where N counts the fetched rows past 10.

Without a portable `origin` the hook prints nothing. A portable origin names a dotted, non-local host and a path:
a local path, `localhost`, or a private or loopback address is not. A failed fetch drops
only its own block; the scope line still prints. Titles and subjects are defused, so they cannot
close the fence.

### Session record

Stop and SessionEnd write the session's checkpoint if it is missing, then start a detached uploader
for its transcript. SessionStart starts the sweep. The hook prints nothing and exits at once.

The uploader reads the main transcript only, never a subagent's, from the checkpoint's offset and
only complete lines. Its text and tool events go to `POST /session_events` in chunks of at most 500
events and about 1,900,000 bytes. Tool input and results are cut at 2,000 characters and other text at
64,000. An event's `cwd` is its transcript entry's own, else the checkpoint's. A chunk the server
answers with 400 is resent line by line, and a line that still gets 400 is skipped and logged; any
other failure stops that session's run and leaves the checkpoint at the last acknowledged line, so
the next run resumes there. A second uploader for a session exits while the first holds its lock.
The sweep goes on to the next session when one fails.

The record is the session verbatim, secrets included, and it is readable through the MCP tools
`list_sessions`, `read_session`, and `search_transcript` by the same author from any machine
([ADR-0017](../../docs/adr/0017-the-session-record-lane.md)), and by every author through
`query_sql` ([ADR-0018](../../docs/adr/0018-a-read-only-sql-tool-over-a-dedicated-role.md)). It never reaches `/search` or `/recall`.

### When memory-base is not configured

When the REST URL, API key or author option is empty, no call is made and nothing is saved. SessionStart
prints only the scope line, and only when the origin is portable. The session record hook uploads
nothing. SessionStart records `configured: false` in `status.json`.

## Data directory

`${CLAUDE_PLUGIN_DATA}` (`~/.claude/plugins/data/<id>/`) holds:

- `status.json`: configured, URL, author, reachable, check time, error. SessionStart writes it.
- `records/<session>.json`: the session record checkpoint: the transcript path, session id, cwd, the
  file's device and inode, the acknowledged offset, and the sha256 of the last acknowledged line.
  `records/<session>.lock` is held by an uploader while it runs. Neither is removed by a hook; the
  sweep removes both once the transcript file is gone and no uploader holds the lock.
- `records.log`: one line per post or failure: time, session, counts, event ids, and errors. It
  never holds event content, is appended to, and is never rotated.

Without `CLAUDE_PLUGIN_DATA` the hooks use a `memory_base_plugin` directory under the system temp directory.

## Scripts

Both live in the repository's `scripts/` directory and are run by hand, not by the plugin.

- `scripts/import_decision_issues.py --repo OWNER/NAME --url URL [--plugin-data DIR] [--dry-run]`:
  one-time, resumable import of a repository's closed `decision` issues into its decision lane. A
  decision's text is the last comment with a `Decision` heading and every comment after it. The
  author in `MEMORY_BASE_AUTHOR` must equal the `author` in the plugin's `status.json`. It refuses a
  scope that already lists 200 decisions. A dry run prints each issue's title and text length.
- `scripts/backfill_sessions.py --url URL [--projects DIR] [--since YYYY-MM-DD] [--state DIR] [--dry-run]`:
  one-time backfill of the main-session transcripts under `~/.claude/projects` into the session record, in
  modification order; `MEMORY_BASE_API_KEY` and `MEMORY_BASE_AUTHOR` must be set. Each transcript's checkpoints
  live in `--state` (default `~/.cache/memory-base-backfill`), so a rerun resumes and a new state directory resends all.

## Check

Run `/memory-base:init` to read the recorded connection and to find hand-installed
`memory_base_*` hook entries in `~/.claude/settings.json` or a `memory-base` entry in
`~/.claude.json`; remove them, because the plugin provides both.
