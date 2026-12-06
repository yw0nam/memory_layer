# ADR-0019: The MCP server advertises no instructions

## Status

Accepted; removes the server instructions that [ADR-0002](0002-messages-addressed-once-claimed-lane.md),
[ADR-0007](0007-notes-stored-without-a-content-gate.md),
[ADR-0010](0010-save-policy-a-minimal-default.md), and
[ADR-0016](0016-a-per-repository-decision-lane-beside-notes.md) name as guidance.

## Context

The MCP `initialize` response may carry an `instructions` string, which a client places in the
agent's context for the whole session. The server sent about 3,900 characters there: search
before a task, the write policy, the message lane, and namespace, author, and curation rules.
The owner gives the agent its instructions at the start of a session and asks for curation
explicitly at its end, so the advertised text repeated what the owner states and took context in
every session.

## Decision

- `FastMCP` is constructed without `instructions`; the `initialize` response carries none.
- The text is deleted, not moved. Each tool's description carries the guidance for that tool.

## Consequences

- No server text tells an agent to call `search_memory` before a task, to list and claim
  messages at session start, or to archive stale notes; the owner's own instructions do.
- A client that connects receives the tool list only; the 18 tools and their descriptions are
  unchanged.
- A contract change updates the tool descriptions and the docs that state the contract; there is
  no instruction text to keep in step.
