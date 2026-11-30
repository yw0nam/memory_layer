"""search() end to end over a fake database and a fake reranker: what reaches the
reranker and what comes back. No DB, no vLLM."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

import httpx
import pytest

from memory_base.retrieval import search

DAY = 86400.0


def memory_row(name: str, ts: float, text: str | None = None) -> dict:
    return {
        "id": name,
        "source_ref": name,
        "chunk_kind": "work",
        "metadata": {},
        "distilled": text or f"{name} body",
        "content_raw": text or f"{name} body",
        "ts_last_active": ts,
        "archived_at": None,
        "occurred_at": None,
    }


class FakeConn:
    def __init__(self, memory_vec=()):
        self.memory_vec = list(memory_vec)

    async def fetch(self, sql: str, *args):
        if "to_bm25query" in sql:
            return []
        return self.memory_vec


class FakeReranker:
    """Scores each document by the first configured marker it contains."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.payloads: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.payloads.append(payload)
        results = [
            {
                "index": i,
                "relevance_score": next(
                    (score for marker, score in self.scores.items() if marker in doc), 0.0
                ),
            }
            for i, doc in enumerate(payload["documents"])
        ]
        return httpx.Response(200, json={"results": results})

    @property
    def documents(self) -> list[str]:
        return self.payloads[-1]["documents"]


@pytest.fixture()
def run_search(monkeypatch):
    monkeypatch.setenv("RERANK_URL", "http://rerank.test")
    monkeypatch.setenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-4B")

    async def embed(query):
        return "[0]"

    monkeypatch.setattr(search, "_embed_query", embed)

    def run(conn: FakeConn, reranker: FakeReranker, query: str = "q", **options):
        @asynccontextmanager
        async def acquire(*args, **kwargs):
            yield conn

        real_client = httpx.AsyncClient

        def client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(reranker.handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(search.db, "acquire", acquire)
        monkeypatch.setattr(httpx, "AsyncClient", client)
        return asyncio.run(search.search(query, **options))

    return run


# ---- no age decay before the reranker --------------------------------------


def test_an_old_memory_with_a_strong_vector_rank_reaches_the_reranker(run_search):
    now = time.time()
    old = memory_row("old-note", now - 400 * DAY)
    fresh = [memory_row(f"fresh-{i:02d}", now - i * 60) for i in range(30)]
    reranker = FakeReranker({"old-note": 0.9})

    hits = run_search(FakeConn(memory_vec=[old, *fresh]), reranker)

    assert any("old-note body" in doc for doc in reranker.documents)
    assert hits[0].meta["id"] == "old-note"


def test_a_search_reranks_twenty_fused_candidates(run_search):
    now = time.time()
    rows = [memory_row(f"cand-{i:02d}", now - i * 60) for i in range(45)]
    reranker = FakeReranker({})

    run_search(FakeConn(memory_vec=rows), reranker)

    assert len(reranker.documents) == 20
    assert all(any(f"cand-{i:02d} body" in d for d in reranker.documents) for i in range(20))


def test_the_multiplicative_age_decay_is_gone():
    assert not hasattr(search, "TIME_DECAY_HALF_LIFE_DAYS")
    assert not hasattr(search, "_apply_time_decay")
    assert not hasattr(search, "_decay_targets")


# ---- rerank top and score floor --------------------------------------------------


def _scored_rows(count: int, chars: int) -> tuple[list[dict], dict[str, float]]:
    now = time.time()
    rows = [
        memory_row(f"note-{i:02d}", now - i * 60, f"note-{i:02d} " + "x" * (chars - 8))
        for i in range(count)
    ]
    # Every other hit scores below MIN_SCORE.
    scores = {f"note-{i:02d}": 0.9 - i * 0.01 - (0.8 if i % 2 else 0.0) for i in range(count)}
    return rows, scores


def test_rerank_top_and_the_floor_apply(run_search):
    rows, scores = _scored_rows(15, 40)

    hits = run_search(FakeConn(memory_vec=rows), FakeReranker(scores))

    assert len(hits) <= search.RERANK_TOP
    assert all(h.score >= search.MIN_SCORE for h in hits)
    assert len(hits) == 8


# ---- hit meta ----------------------------------------------------------------


def test_memory_hit_meta_carries_the_superseded_id_when_recorded(run_search):
    row = memory_row("replacing-note", time.time())
    row["metadata"] = {"supersedes": "note:old0000000000"}

    hits = run_search(
        FakeConn(memory_vec=[row]),
        FakeReranker({"replacing-note": 0.9}),
    )

    assert hits[0].meta["supersedes"] == "note:old0000000000"


def test_memory_hit_meta_reports_no_superseded_id_when_unrecorded(run_search):
    hits = run_search(
        FakeConn(memory_vec=[memory_row("plain-note", time.time())]),
        FakeReranker({"plain-note": 0.9}),
    )

    assert hits[0].meta["supersedes"] is None
