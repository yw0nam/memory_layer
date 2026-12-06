"""The MCP initialize response carries no server instructions: no DB/network access."""

from __future__ import annotations

from memory_base.serve.mcp_server import mcp


def test_initialize_response_carries_no_instructions():
    assert mcp._mcp_server.create_initialization_options().instructions is None
