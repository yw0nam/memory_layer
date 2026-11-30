"""Unit tests for the usage instructions the MCP server advertises: no DB/network access.

The string is only useful if it reaches the client, so the delivery path
(`create_initialization_options()`, which fills the `initialize` response) is
asserted rather than the module constant on its own.
"""

from __future__ import annotations

from memory_base.serve.mcp_server import SERVER_INSTRUCTIONS, mcp


def test_initialize_response_carries_the_instructions():
    options = mcp._mcp_server.create_initialization_options()

    assert options.instructions == SERVER_INSTRUCTIONS
    assert SERVER_INSTRUCTIONS.strip()


def test_instructions_name_the_tools_each_rule_routes_to():
    assert "search_memory" in SERVER_INSTRUCTIONS
    assert "read_notes" in SERVER_INSTRUCTIONS


def test_instructions_describe_the_curation_workflow():
    assert "archive_notes" in SERVER_INSTRUCTIONS
    assert "delete_notes" in SERVER_INSTRUCTIONS


def test_instructions_cover_the_message_lane_workflow():
    # list + claim at session start, so addressed signals are not missed.
    assert "list_messages" in SERVER_INSTRUCTIONS
    assert "claim_message" in SERVER_INSTRUCTIONS
    # A claim is explicit; nothing (including hooks) claims automatically.
    assert "never automatically" in SERVER_INSTRUCTIONS
    assert "prefetch hook" in SERVER_INSTRUCTIONS


def test_instructions_route_handoffs_to_scope_bound_state():
    assert "handoff" in SERVER_INSTRUCTIONS
    assert "in_progress" in SERVER_INSTRUCTIONS
    assert "completed" in SERVER_INSTRUCTIONS
    assert "repo:" in SERVER_INSTRUCTIONS
    assert "project:" in SERVER_INSTRUCTIONS


def test_instructions_draw_the_message_vs_note_line():
    # Operational one-time signal vs durable knowledge.
    assert "durable knowledge" in SERVER_INSTRUCTIONS
    assert "one-time" in SERVER_INSTRUCTIONS
    assert "the right carrier for progress and next steps" in " ".join(SERVER_INSTRUCTIONS.split())
    assert "never embedded" in SERVER_INSTRUCTIONS


def test_instructions_route_repository_decisions_to_the_decision_lane():
    flat = " ".join(SERVER_INSTRUCTIONS.split())
    assert "decision lane" in flat
    assert "list_decisions" in flat
    assert "get_decision" in flat
    assert "record_decision" in flat
    assert "retire_decision" in flat
    assert "only when the owner asks" in flat
    assert "earlier decisions" not in flat


def test_instructions_say_the_session_record_exists_and_is_read_on_demand():
    flat = " ".join(SERVER_INSTRUCTIONS.split())
    assert "session record" in flat
    assert "search_transcript" in flat
    assert "on demand" in flat


def test_instructions_state_the_header_author_and_the_read_scope():
    flat = " ".join(SERVER_INSTRUCTIONS.split())
    assert "X-Author" in flat
    assert "your own notes and shared notes" in flat
    assert 'author=["natsume", "claude-code"]' in flat
    assert "shared: true" in flat
    assert "names its author" not in flat
