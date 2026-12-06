"""MCP server exposing memory_base's REST API as thin tools.

Transport is stdio by default (local dev); set MCP_TRANSPORT=sse|streamable-http
to serve over HTTP instead (e.g. in Docker). MCP_HOST/MCP_PORT control the
bind address (defaults 0.0.0.0:8765).

Every REST call carries the X-API-Key and X-Author headers: over streamable HTTP
they are read from the incoming MCP request's own headers and forwarded verbatim;
over stdio (no HTTP request to read from) they come from the MEMORY_API_KEY and
MEMORY_AUTHOR environment variables.

Claude Code reaches the server through the memory-base plugin's `.mcp.json` (streamable
HTTP, X-API-Key from the plugin's configuration); stdio stays for local runs with
MEMORY_API_KEY.

Run directly:
    uv run python -m memory_base.serve.mcp_server
"""

from __future__ import annotations

import logging
import os
from typing import Mapping

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from memory_base.core.logger import setup_logging
from memory_base.serve import sql
from memory_base.serve.decisions import tools as decision_tools
from memory_base.serve.messages import tools as message_tools
from memory_base.serve.notes import tools as note_tools
from memory_base.serve.search import tools as search_tools
from memory_base.serve.sessions import tools as session_tools

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765


def resolve_transport_security(
    env: Mapping[str, str],
) -> TransportSecuritySettings | None:
    """Return configured transport security or defer to FastMCP defaults."""
    allowed_hosts = [
        host.strip() for host in env.get("MCP_ALLOWED_HOSTS", "").split(",") if host.strip()
    ]
    if not allowed_hosts:
        return None
    return TransportSecuritySettings(allowed_hosts=allowed_hosts)


mcp = FastMCP(
    "memory-base",
    transport_security=resolve_transport_security(os.environ),
)


mcp.tool()(search_tools.search_memory)
mcp.tool()(note_tools.list_notes)
mcp.tool()(note_tools.read_notes)
mcp.tool()(note_tools.save_memory)
mcp.tool()(message_tools.send_message)
mcp.tool()(message_tools.list_messages)
mcp.tool()(message_tools.claim_message)
mcp.tool()(message_tools.cancel_message)
mcp.tool()(decision_tools.record_decision)
mcp.tool()(decision_tools.retire_decision)
mcp.tool()(decision_tools.list_decisions)
mcp.tool()(decision_tools.get_decision)
mcp.tool()(session_tools.list_sessions)
mcp.tool()(session_tools.read_session)
mcp.tool()(session_tools.search_transcript)
mcp.tool(structured_output=False)(sql.query_sql)
mcp.tool()(note_tools.archive_notes)
mcp.tool()(note_tools.delete_notes)


def quiet_request_noise() -> None:
    """Routine Ping/ListTools request lines drown real events at INFO."""
    logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)


def resolve_transport(env: Mapping[str, str]) -> tuple[str, str, int]:
    """Return (transport, host, port) from the MCP environment settings.

    MCP_TRANSPORT defaults to stdio; MCP_HOST defaults to "0.0.0.0"; MCP_PORT
    defaults to 8765. An invalid transport value raises ValueError.
    """
    transport = env.get("MCP_TRANSPORT", "stdio").lower()
    if transport not in ("stdio", "sse", "streamable-http"):
        raise ValueError(f"invalid MCP_TRANSPORT: {transport!r}")
    host = env.get("MCP_HOST", DEFAULT_HOST)
    port_raw = env.get("MCP_PORT", str(DEFAULT_PORT))
    try:
        port = int(port_raw)
    except ValueError as e:
        raise ValueError(f"invalid MCP_PORT: {port_raw!r}") from e
    return transport, host, port


if __name__ == "__main__":
    setup_logging()
    quiet_request_noise()
    _transport, _host, _port = resolve_transport(os.environ)
    if _transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.settings.host = _host
        mcp.settings.port = _port
        mcp.run(transport=_transport)
