"""REST routes for agent notes: saving, listing, and curation."""

from __future__ import annotations

import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse

from memory_base.retrieval.search import normalize_namespaces
from memory_base.serve.access.namespaces import DEFAULT_NAMESPACE
from memory_base.serve.common.http import (
    error,
    json_body,
    note_scope,
    reject_author,
)
from memory_base.serve.notes import curation, store


def _ids(body: dict[str, Any]) -> list[str] | None:
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
        return None
    return ids


def _refuse_missing(ids: list[str], rows: list[dict], noun: str) -> JSONResponse | None:
    """A 400 naming the requested ids absent from rows; None when every id was found."""
    missing = sorted(set(ids) - {row["id"] for row in rows})
    if not missing:
        return None
    return JSONResponse(
        {
            "error": f"{len(missing)} of {len(set(ids))} ids are not {noun}: {', '.join(missing)}",
            "missing": missing,
        },
        status_code=400,
    )


async def save_route(request: Request) -> JSONResponse:
    """Validate and store an agent-authored memory request; omitted namespace lands in `default`."""
    try:
        body = await json_body(request)
    except Exception as exc:
        return error(f"invalid JSON body: {exc}")
    if rejected := reject_author(body):
        return rejected

    namespace = body.get("namespace", DEFAULT_NAMESPACE)
    if not isinstance(namespace, str) or not namespace.strip():
        return error("namespace must be a non-empty string")
    if "occurred_at" in body and body["occurred_at"] is None:
        return error("occurred_at must be an ISO 8601 date or datetime string")
    allow_similar = body.get("allow_similar", False)
    if not isinstance(allow_similar, bool):
        return error("allow_similar must be a boolean")
    shared = body.get("shared", False)
    if not isinstance(shared, bool):
        return error("shared must be a boolean")
    try:
        result = await store.save_note(
            body.get("content", ""),
            kind=body.get("kind"),
            tags=body.get("tags"),
            supersedes=body.get("supersedes"),
            namespace=namespace,
            occurred_at=body.get("occurred_at"),
            author=request.state.author,
            allow_similar=allow_similar,
            shared=shared,
        )
    except store.SimilarNotesError as exc:
        return JSONResponse({"error": str(exc), "similar": exc.similar}, status_code=409)
    except store.CredentialNoteError as exc:
        return error(str(exc), 409)
    except ValueError as exc:
        return error(str(exc))
    return JSONResponse(result)


async def list_route(request: Request) -> JSONResponse:
    """List agent notes by filters alone — no query, no embedding."""
    params = request.query_params
    try:
        limit = int(params.get("limit", str(store.LIST_NOTES_DEFAULT_LIMIT)))
    except ValueError:
        return error("limit must be an integer")
    include_archived = params.get("include_archived", "false").lower()
    if include_archived not in ("true", "false"):
        return error("include_archived must be true or false")
    try:
        requested_namespaces = normalize_namespaces(params.getlist("namespace") or None)
        authors, visible_to = note_scope(request.state.author, params.getlist("author") or None)
    except ValueError as exc:
        return error(str(exc))
    try:
        rows = await store.list_notes(
            tags=params.getlist("tags") or None,
            kind=params.get("kind") or None,
            namespaces=requested_namespaces,
            include_archived=include_archived == "true",
            since=params.get("since"),
            until=params.get("until"),
            authors=authors,
            visible_to=visible_to,
            limit=limit,
        )
    except ValueError as exc:
        return error(str(exc))
    return JSONResponse(rows)


async def read_route(request: Request) -> JSONResponse:
    """The full text of 1 to 5 agent notes by id, whatever their author or namespace."""
    requested = request.query_params.getlist("id")
    if not 1 <= len(requested) <= store.READ_NOTES_MAX_IDS:
        return error(f"id must be given 1 to {store.READ_NOTES_MAX_IDS} times")
    ids = list(dict.fromkeys(requested))
    rows = await store.read_notes(ids)
    found = {row["id"] for row in rows}
    if missing := [note_id for note_id in ids if note_id not in found]:
        return error(f"no agent notes: {', '.join(missing)}", 404)
    return JSONResponse(rows)


async def delete_route(request: Request) -> JSONResponse:
    """Preview or delete selected agent notes."""
    try:
        body = await json_body(request)
    except Exception as exc:
        return error(f"invalid JSON body: {exc}")
    if rejected := reject_author(body):
        return rejected
    ids = _ids(body)
    if ids is None:
        return error("ids must be a non-empty list")
    rows = await curation.notes_by_ids(ids)
    if refused := _refuse_missing(ids, rows, "agent notes"):
        return refused
    if body.get("confirm") is True:
        deleted = await curation.delete_notes(ids)
        return JSONResponse({"deleted": deleted})
    return JSONResponse({"rows": rows})


async def archive_route(request: Request) -> JSONResponse:
    """Preview or archive the agent notes named by ids."""
    try:
        body = await json_body(request)
    except Exception as exc:
        return error(f"invalid JSON body: {exc}")
    if rejected := reject_author(body):
        return rejected
    ids = _ids(body)
    if ids is None:
        return error("ids must be a non-empty list")
    rows = await curation.rows_by_ids(ids)
    if refused := _refuse_missing(ids, rows, "active notes"):
        return refused
    if body.get("confirm") is True:
        archived = await curation.archive_rows(ids, time.time(), archived_by=request.state.author)
        return JSONResponse({"archived": archived})
    return JSONResponse({"notes_to_archive": rows})
