"""GET /notes: deterministic note listing without a search query.

Route tests monkeypatch ``store.list_notes`` (parse/validate/delegate only);
``store.list_notes`` itself is exercised against a fake connection, so no DB,
no network, and no embedding call anywhere on this read path.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from starlette.testclient import TestClient

from memory_base.serve import api
from memory_base.serve.notes import store

client = TestClient(api.app, headers={"X-API-Key": "test-key", "X-Author": "claude-code"})

AUG_12 = datetime(2026, 8, 12, tzinfo=timezone.utc).timestamp()


def _capture_list_notes(monkeypatch, rows=None):
    captured = {}

    async def fake_list_notes(**kwargs):
        captured.update(kwargs)
        return rows or []

    monkeypatch.setattr(store, "list_notes", fake_list_notes)
    return captured


# ---- route: parse/validate/delegate ----------------------------------------


def test_list_notes_defaults(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    response = client.get("/notes")
    assert response.status_code == 200
    assert response.json() == []
    assert captured["tags"] is None
    assert captured["kind"] is None
    assert captured["since"] is None
    assert captured["until"] is None
    assert captured["include_archived"] is False
    assert captured["limit"] == 50
    assert captured["namespaces"] is None  # stubbed identity is admin
    assert captured["authors"] is None
    assert captured["visible_to"] == "claude-code"


def test_list_notes_forwards_every_filter(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    response = client.get(
        "/notes?tags=infra&tags=db&kind=work"
        "&since=2026-08-01&until=2026-08-12&limit=5&include_archived=true"
    )
    assert response.status_code == 200
    assert captured["tags"] == ["infra", "db"]
    assert captured["kind"] == "work"
    assert captured["since"] == "2026-08-01"
    assert captured["until"] == "2026-08-12"
    assert captured["limit"] == 5
    assert captured["include_archived"] is True


def test_list_notes_forwards_the_author_filter(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    response = client.get("/notes?author=natsume")
    assert response.status_code == 200
    assert captured["authors"] == ["natsume"]
    assert captured["visible_to"] is None


def test_list_notes_omitted_author_filter_is_the_default_scope(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    response = client.get("/notes")
    assert response.status_code == 200
    assert captured["authors"] is None
    assert captured["visible_to"] == "claude-code"


def test_list_notes_author_all_covers_every_author(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    response = client.get("/notes?author=all")
    assert response.status_code == 200
    assert captured["authors"] is None
    assert captured["visible_to"] is None


def test_list_notes_invalid_author_400():
    response = client.get("/notes?author=Bad")
    assert response.status_code == 400
    assert response.json()["error"] == 'author must be "all" or a list of author slugs'


def test_list_notes_invalid_limit_400():
    response = client.get("/notes?limit=lots")
    assert response.status_code == 400
    assert "limit" in response.json()["error"]


def test_list_notes_invalid_include_archived_400():
    response = client.get("/notes?include_archived=maybe")
    assert response.status_code == 400
    assert "include_archived" in response.json()["error"]


def test_list_notes_value_error_maps_to_400(monkeypatch):
    async def fake_list_notes(**kwargs):
        raise ValueError("since must be earlier than until")

    monkeypatch.setattr(store, "list_notes", fake_list_notes)
    response = client.get("/notes?since=2026-08-13&until=2026-08-12")
    assert response.status_code == 400
    assert "earlier" in response.json()["error"]


# ---- route: namespace filter -------------------------------------------------


def test_list_notes_without_a_namespace_filter_covers_every_namespace(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    assert client.get("/notes").status_code == 200
    assert captured["namespaces"] is None


def test_list_notes_explicit_namespace_narrows_the_filter(monkeypatch):
    captured = _capture_list_notes(monkeypatch)
    assert client.get("/notes?namespace=alice-notes").status_code == 200
    assert captured["namespaces"] == ["alice-notes"]


# ---- store.list_notes: SQL shape and row mapping ----------------------------


class FakeConnection:
    def __init__(self, rows):
        self.rows = rows
        self.query: str | None = None
        self.args: tuple | None = None

    async def fetch(self, query, *args):
        self.query = query
        self.args = args
        return self.rows


def _patch_conn(monkeypatch, conn):
    @asynccontextmanager
    async def acquire(timeout=None):
        yield conn

    monkeypatch.setattr(store.db, "acquire", acquire)


def _row(**overrides):
    row = {
        "id": "note:abc",
        "kind": "work",
        "text": "hello",
        "metadata": {"tags": ["infra"]},
        "ts_last_active": AUG_12,
        "namespace": "default",
        "archived_at": None,
        "occurred_at": None,
    }
    row.update(overrides)
    return row


def test_list_notes_queries_agent_notes_newest_first(monkeypatch):
    conn = FakeConnection([])
    _patch_conn(monkeypatch, conn)
    asyncio.run(store.list_notes())
    assert "source_type = 'agent_note'" in conn.query
    assert "ORDER BY ts_last_active DESC" in conn.query
    assert conn.args[0] == 50  # limit rides as $1, matching the predicate offset


def test_list_notes_maps_rows_to_response_shape(monkeypatch):
    conn = FakeConnection([_row()])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert rows == [
        {
            "id": "note:abc",
            "kind": "work",
            "title": "hello",
            "tags": ["infra"],
            "author": None,
            "namespace": "default",
            "date": "2026-08-12",
        }
    ]


def test_list_notes_reports_shared_only_when_set(monkeypatch):
    conn = FakeConnection([_row(metadata={"tags": [], "shared": True})])
    _patch_conn(monkeypatch, conn)
    [row] = asyncio.run(store.list_notes())
    assert row["shared"] is True


def test_list_notes_forwards_the_visible_to_scope(monkeypatch):
    conn = FakeConnection([])
    _patch_conn(monkeypatch, conn)
    asyncio.run(store.list_notes(visible_to="claude-code"))
    assert "metadata @> '{\"shared\": true}'::jsonb" in conn.query
    assert "claude-code" in conn.args


def test_list_notes_marks_archived_rows(monkeypatch):
    conn = FakeConnection([_row(archived_at=AUG_12)])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes(include_archived=True))
    assert rows[0]["archived"] is True


def test_list_notes_rows_carry_a_title_and_no_text(monkeypatch):
    conn = FakeConnection([_row(text="Deploy gate\n" + "x" * 3000)])
    _patch_conn(monkeypatch, conn)
    [row] = asyncio.run(store.list_notes())
    assert row["title"] == "Deploy gate"
    assert "text" not in row


def test_list_notes_forwards_filters_into_predicates(monkeypatch):
    conn = FakeConnection([])
    _patch_conn(monkeypatch, conn)
    asyncio.run(
        store.list_notes(
            tags=["Infra "],
            kind="work",
            namespaces=["team-a"],
            since="2026-08-01",
            until="2026-08-12",
            limit=5,
        )
    )
    assert conn.args[0] == 5
    assert "archived_at IS NULL" in conn.query
    assert ["infra"] in conn.args  # tags normalized like the search filter
    assert ["team-a"] in conn.args


def test_list_notes_returns_the_recorded_author(monkeypatch):
    conn = FakeConnection([_row(metadata={"tags": [], "author": "natsume"})])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert rows[0]["author"] == "natsume"


def test_list_notes_omits_archived_by_when_unrecorded(monkeypatch):
    conn = FakeConnection([_row()])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert "archived_by" not in rows[0]


def test_list_notes_reports_archived_by_when_recorded(monkeypatch):
    conn = FakeConnection(
        [_row(archived_at=AUG_12, metadata={"tags": [], "archived_by": "claude-code"})]
    )
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes(include_archived=True))
    assert rows[0]["archived_by"] == "claude-code"


def test_list_notes_exposes_the_superseded_id_when_recorded(monkeypatch):
    conn = FakeConnection([_row(metadata={"tags": ["infra"], "supersedes": "note:old0000000000"})])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert rows[0]["supersedes"] == "note:old0000000000"


def test_list_notes_omits_the_superseded_key_when_unrecorded(monkeypatch):
    conn = FakeConnection([_row()])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert "supersedes" not in rows[0]


def test_list_notes_omits_the_superseded_key_when_null(monkeypatch):
    conn = FakeConnection([_row(metadata={"tags": [], "supersedes": None})])
    _patch_conn(monkeypatch, conn)
    rows = asyncio.run(store.list_notes())
    assert "supersedes" not in rows[0]


def test_list_notes_reports_lineage_fields_when_recorded(monkeypatch):
    metadata = {
        "tags": ["infra"],
        "replaced_by": "note:new0000000000",
        "archived_by": "natsume",
    }
    conn = FakeConnection([_row(metadata=metadata)])
    _patch_conn(monkeypatch, conn)
    [row] = asyncio.run(store.list_notes())
    assert row["replaced_by"] == "note:new0000000000"
    assert row["archived_by"] == "natsume"


def test_list_notes_reports_every_lineage_field_it_records(monkeypatch):
    metadata = {
        "tags": ["infra"],
        "supersedes": "note:old0000000000",
        "archived_by": "natsume",
        "replaced_by": "note:new0000000000",
    }
    conn = FakeConnection([_row(metadata=metadata, archived_at=AUG_12)])
    _patch_conn(monkeypatch, conn)
    [row] = asyncio.run(store.list_notes(include_archived=True))
    for field in store.LINEAGE_FIELDS:
        if field in metadata:
            assert row[field] == metadata[field]


def test_list_notes_omits_lineage_fields_when_unrecorded(monkeypatch):
    conn = FakeConnection([_row()])
    _patch_conn(monkeypatch, conn)
    [row] = asyncio.run(store.list_notes())
    assert not {"replaced_by", "archived_by", "supersedes"} & set(row)


def test_list_notes_filters_by_author(monkeypatch):
    conn = FakeConnection([])
    _patch_conn(monkeypatch, conn)
    asyncio.run(store.list_notes(authors=["natsume"]))
    assert "metadata->>'author' = ANY($" in conn.query
    assert ["natsume"] in conn.args


def test_list_notes_scope_clause_is_and_ed_with_the_others(monkeypatch):
    conn = FakeConnection([])
    _patch_conn(monkeypatch, conn)
    asyncio.run(store.list_notes(authors=["natsume"], visible_to="claude-code"))
    assert "metadata->>'author' = ANY($" in conn.query
    assert "metadata @> '{\"shared\": true}'::jsonb" in conn.query


@pytest.mark.parametrize("limit", [0, 201, "many", True])
def test_list_notes_rejects_bad_limit(monkeypatch, limit):
    _patch_conn(monkeypatch, FakeConnection([]))
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(store.list_notes(limit=limit))


def test_list_notes_rejects_unknown_kind(monkeypatch):
    _patch_conn(monkeypatch, FakeConnection([]))
    with pytest.raises(ValueError, match="kind"):
        asyncio.run(store.list_notes(kind="reminder"))


# ---- store.read_notes: full text by id ----------------------------------------


def test_read_notes_returns_header_fields_and_the_full_text_in_id_order(monkeypatch):
    rows = [
        _row(id="note:b", text="Second\nbody b"),
        _row(id="note:a", text="First\n" + "x" * 3000),
    ]
    conn = FakeConnection(rows)
    _patch_conn(monkeypatch, conn)
    out = asyncio.run(store.read_notes(["note:a", "note:b"]))
    assert [n["id"] for n in out] == ["note:a", "note:b"]
    assert out[0]["title"] == "First" and len(out[0]["text"]) == 3006
    assert out[1]["text"] == "Second\nbody b"
    assert out[0]["date"] == "2026-08-12" and out[0]["namespace"] == "default"


def test_read_notes_reaches_any_author_and_namespace_and_archived_rows(monkeypatch):
    lineage = {"tags": [], "author": "natsume", "replaced_by": "note:new"}
    conn = FakeConnection([_row(archived_at=AUG_12, namespace="team-a", metadata=lineage)])
    _patch_conn(monkeypatch, conn)
    [note] = asyncio.run(store.read_notes(["note:abc"]))
    assert note["archived"] is True and note["replaced_by"] == "note:new"
    assert note["author"] == "natsume" and note["namespace"] == "team-a"
    for predicate in ("author", "namespace", "archived_at"):
        assert predicate not in conn.query.split("WHERE")[1]
    assert "id = ANY($1::text[])" in conn.query


# ---- route: GET /notes/read --------------------------------------------------


def _fake_read(monkeypatch, found):
    captured = {}

    async def fake_read_notes(ids):
        captured["ids"] = ids
        return [{"id": i, "title": i, "text": f"text {i}"} for i in ids if i in found]

    monkeypatch.setattr(store, "read_notes", fake_read_notes)
    return captured


def test_read_notes_route_returns_the_rows_and_dedupes_in_request_order(monkeypatch):
    captured = _fake_read(monkeypatch, {"a", "b"})
    response = client.get("/notes/read?id=b&id=a&id=b")
    assert response.status_code == 200
    assert captured["ids"] == ["b", "a"]
    assert [n["text"] for n in response.json()] == ["text b", "text a"]


@pytest.mark.parametrize(
    "query", ["", "?id=1&id=2&id=3&id=4&id=5&id=6", "?id=1&id=1&id=1&id=1&id=1&id=1"]
)
def test_read_notes_route_wants_one_to_five_ids(monkeypatch, query):
    _fake_read(monkeypatch, set())
    response = client.get(f"/notes/read{query}")
    assert response.status_code == 400
    assert response.json()["error"] == "id must be given 1 to 5 times"


def test_read_notes_route_names_the_missing_ids_with_a_404(monkeypatch):
    _fake_read(monkeypatch, {"a"})
    response = client.get("/notes/read?id=a&id=ghost&id=gone")
    assert response.status_code == 404
    assert response.json()["error"] == "no agent notes: ghost, gone"
