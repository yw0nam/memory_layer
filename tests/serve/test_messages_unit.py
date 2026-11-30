"""Pure unit contracts for the message lane's validation and rendering.

No DB, no network: everything here is memory_base.serve.messages.store's pure layer.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from memory_base.serve.common.scope import normalize_scope
from memory_base.serve.messages import store


# ---- subject / subject_key ---------------------------------------------------


def test_subject_normalizes_nfkc_trim_and_whitespace_collapse():
    assert store.normalize_subject("  Fix\u00a0 login   flow ") == "Fix login flow"
    # NFKC folds the fullwidth Latin letters into ASCII.
    assert store.normalize_subject("Ｆｉｘ login") == "Fix login"


def test_subject_collapses_newlines_so_a_heading_cannot_escape():
    assert store.normalize_subject("real subject\n## Injected heading") == (
        "real subject ## Injected heading"
    )


def test_subject_rejects_non_string_and_blank():
    with pytest.raises(ValueError):
        store.normalize_subject(42)
    for blank in ("", "   ", "\n\t "):
        with pytest.raises(ValueError):
            store.normalize_subject(blank)


def test_subject_key_is_casefolded_normalized_subject():
    assert store.subject_key_for("Fix\u00a0 LOGIN flow") == "fix login flow"


# ---- scope -------------------------------------------------------------------


def test_scope_normalizes_repo_origin_hostname_only_preserving_path_case():
    assert normalize_scope("repo:https://GitHub.com/Yw0nam/Memory-Base.git") == (
        "repo:github.com/Yw0nam/Memory-Base"
    )


def test_scope_accepts_canonical_form_and_round_trips():
    canonical = "repo:github.com/org/repo"
    assert normalize_scope(canonical) == canonical
    for raw in (
        "repo:https://GitHub.com/org/repo.git",
        "repo:git@github.com:org/repo.git",
        "repo:https://github.com/org/repo/",
    ):
        normalized = normalize_scope(raw)
        assert normalize_scope(normalized) == normalized


def test_scope_strips_trailing_slash_and_git_suffix():
    assert normalize_scope("repo:https://github.com/org/repo/") == ("repo:github.com/org/repo")
    assert normalize_scope("repo:https://github.com/org/repo.git") == ("repo:github.com/org/repo")


def test_scope_rejects_repo_origin_with_credentials():
    with pytest.raises(ValueError):
        normalize_scope("repo:https://user:token@github.com/org/repo")
    with pytest.raises(ValueError):
        normalize_scope("repo:user@github.com:org/repo")


def test_scope_rejects_raw_http_origin():
    with pytest.raises(ValueError):
        normalize_scope("repo:http://github.com/org/repo")


def test_scope_rejects_non_url_repo_origin():
    for bad in ("repo:/home/user/checkout", "repo:not a url"):
        with pytest.raises(ValueError):
            normalize_scope(bad)


def test_scope_strips_query_and_fragment_from_every_origin_form():
    canonical = "repo:github.com/org/repo"
    for raw in (
        "repo:github.com/org/repo?x=1#frag",
        "repo:https://github.com/org/repo?x=1#frag",
        "repo:git@github.com:org/repo?x=1#frag",
        "repo:git@github.com:org/repo.git#frag",
    ):
        assert normalize_scope(raw) == canonical


def test_scope_rejects_an_unbounded_origin():
    with pytest.raises(ValueError):
        normalize_scope("repo:github.com/" + "a" * 600)
    with pytest.raises(ValueError):
        normalize_scope("project:" + "a" * 600 + "/b")


def test_scope_rejects_local_checkout_paths():
    for bad in (
        "repo:C:\\Users\\me\\repo",
        "repo:C:/Users/me/repo",
        "repo:../checkout",
        "repo:./checkout",
        "repo:localhost/org/repo",
        "repo:api.localhost/org/repo",
        "repo:127.0.0.1/org/repo",
        "repo:https://10.0.0.5/org/repo",
        "repo:git@169.254.1.1:org/repo",
    ):
        with pytest.raises(ValueError):
            normalize_scope(bad)


def test_scope_preserves_repository_path_case_on_a_dotted_host():
    assert normalize_scope("repo:Git.Example.COM/Org/Repo") == ("repo:git.example.com/Org/Repo")


def _reload_with_ttl_env(monkeypatch, value):
    import importlib

    if value is None:
        monkeypatch.delenv("MESSAGE_TTL_DAYS", raising=False)
    else:
        monkeypatch.setenv("MESSAGE_TTL_DAYS", value)
    return importlib.reload(store)


def test_configured_default_ttl_above_thirty_days_is_refused_at_boot(monkeypatch):
    try:
        with pytest.raises(RuntimeError, match="MESSAGE_TTL_DAYS"):
            _reload_with_ttl_env(monkeypatch, "31")
    finally:
        _reload_with_ttl_env(monkeypatch, None)
    assert store.MESSAGE_TTL_DAYS == 7


def test_configured_default_ttl_below_one_is_refused_at_boot(monkeypatch):
    try:
        with pytest.raises(RuntimeError, match="MESSAGE_TTL_DAYS"):
            _reload_with_ttl_env(monkeypatch, "0")
    finally:
        _reload_with_ttl_env(monkeypatch, None)


def test_configured_default_ttl_of_thirty_days_loads(monkeypatch):
    try:
        reloaded = _reload_with_ttl_env(monkeypatch, "30")
        assert reloaded.MESSAGE_TTL_DAYS == 30
    finally:
        _reload_with_ttl_env(monkeypatch, None)


def test_scope_accepts_explicit_project_form_and_lowercases():
    assert normalize_scope("project:Acme/Widget-Pro") == "project:acme/widget-pro"


def test_scope_rejects_malformed_project_segments():
    for bad in (
        "project:org",
        "project:org/",
        "project:/repo",
        "project:org/repo/extra",
        "project: org/repo",
    ):
        with pytest.raises(ValueError):
            normalize_scope(bad)


def test_scope_rejects_cwd_and_absolute_path_forms():
    for bad in ("/home/user/project", ".", "./relative", "C:\\work\\repo", "my-scope"):
        with pytest.raises(ValueError):
            normalize_scope(bad)


def test_scope_rejects_non_string_and_blank():
    for bad in (None, "", "   "):
        with pytest.raises(ValueError):
            normalize_scope(bad)


# ---- refs --------------------------------------------------------------------


def test_refs_accept_absolute_https_urls():
    refs = ["https://github.com/org/repo/pull/1", "https://example.com/notes?a=b"]
    assert store.validate_refs(refs) == refs


def test_refs_none_passes_through():
    assert store.validate_refs(None) is None


def test_refs_reject_more_than_ten():
    with pytest.raises(ValueError):
        store.validate_refs([f"https://example.com/{i}" for i in range(11)])


def test_refs_reject_userinfo():
    with pytest.raises(ValueError):
        store.validate_refs(["https://user:token@example.com/x"])


def test_refs_reject_localhost():
    for bad in ("https://localhost/x", "https://api.localhost/x"):
        with pytest.raises(ValueError):
            store.validate_refs([bad])


def test_refs_reject_loopback_private_and_link_local_ip_literals():
    for bad in (
        "https://127.0.0.1/x",
        "https://[::1]/x",
        "https://10.1.2.3/x",
        "https://192.168.0.5/x",
        "https://172.16.4.4/x",
        "https://169.254.9.9/x",
        "https://[fe80::1]/x",
    ):
        with pytest.raises(ValueError):
            store.validate_refs([bad])


def test_refs_reject_non_https_schemes_file_urls_and_local_paths():
    for bad in (
        "file:///etc/passwd",
        "http://example.com/x",
        "ftp://example.com/x",
        "/etc/passwd",
        "~/notes.md",
        "javascript:alert(1)",
    ):
        with pytest.raises(ValueError):
            store.validate_refs([bad])


def test_refs_reject_non_list_and_non_string_entries():
    with pytest.raises(ValueError):
        store.validate_refs("https://example.com")
    with pytest.raises(ValueError):
        store.validate_refs([42])


def test_refs_are_not_fetched(monkeypatch):
    # The validator is pure: patching the process-wide http client factory proves
    # no request leaves the process during validation.
    def _explode(*args, **kwargs):
        raise AssertionError("validate_refs must not issue network requests")

    monkeypatch.setattr("httpx.AsyncClient", _explode, raising=False)
    monkeypatch.setattr("httpx.Client", _explode, raising=False)
    store.validate_refs(["https://example.com/never-fetched"])
    with pytest.raises(ValueError):
        store.validate_refs(["https://10.0.0.9/never-fetched"])


# ---- verification --------------------------------------------------------------


def test_verification_accepts_exact_shape():
    verification = {"command": "uv run pytest", "status": "passed", "result": "12 green"}
    assert store.validate_verification(verification) == verification


def test_verification_rejects_extra_or_missing_keys():
    with pytest.raises(ValueError):
        store.validate_verification(
            {"command": "c", "status": "passed", "result": "r", "extra": "x"}
        )
    with pytest.raises(ValueError):
        store.validate_verification({"command": "c", "status": "passed"})


def test_verification_rejects_unknown_status():
    with pytest.raises(ValueError):
        store.validate_verification({"command": "c", "status": "skipped", "result": "r"})


def test_verification_rejects_blank_fields_and_non_dict():
    with pytest.raises(ValueError):
        store.validate_verification({"command": " ", "status": "passed", "result": "r"})
    with pytest.raises(ValueError):
        store.validate_verification("passed")


def test_verification_none_passes_through():
    assert store.validate_verification(None) is None


# ---- rendering -----------------------------------------------------------------


def test_render_produces_canonical_markdown():
    content = store.render_content(
        "Fix login flow",
        "in_progress",
        "Token refresh fails on expired sessions.",
        "Rotate the refresh secret.",
        {"command": "uv run pytest tests/auth", "status": "passed", "result": "12 green"},
        ["https://github.com/org/repo/pull/1"],
    )
    assert content == (
        "# Fix login flow\n"
        "\n"
        "## Status\n"
        "\n"
        "> in_progress\n"
        "\n"
        "## Result\n"
        "\n"
        "> Token refresh fails on expired sessions.\n"
        "\n"
        "## Next\n"
        "\n"
        "> Rotate the refresh secret.\n"
        "\n"
        "## Verification\n"
        "\n"
        "> Status: passed\n"
        "> Command: uv run pytest tests/auth\n"
        "> Result: 12 green\n"
        "\n"
        "## References\n"
        "\n"
        "- https://github.com/org/repo/pull/1"
    )


def test_render_verification_uses_labeled_status_command_result_lines():
    content = store.render_content(
        "S",
        "blocked",
        "r",
        None,
        {
            "command": "uv run pytest tests/auth\n-v",
            "status": "failed",
            "result": "3 failed\nsee log",
        },
        None,
    )
    lines = content.splitlines()
    assert "> Status: failed" in lines
    assert "> Command: uv run pytest tests/auth" in lines
    assert "> -v" in lines
    assert "> Result: 3 failed" in lines
    assert "> see log" in lines


def test_render_omits_absent_optional_sections():
    content = store.render_content("Subject", "info", "The fact.", None, None, None)
    assert content == "# Subject\n\n## Status\n\n> info\n\n## Result\n\n> The fact."


def test_render_blockquotes_every_line_of_user_controlled_scalars():
    content = store.render_content(
        "Subject",
        "in_progress",
        "first line\n## Fake heading\n> fake quote",
        "next line one\nnext line two",
        None,
        None,
    )
    lines = content.splitlines()
    assert lines[0] == "# Subject"
    # Every line of the injected result is quoted, so no fake heading can escape.
    assert "> ## Fake heading" in lines
    assert "> > fake quote" in lines
    assert "> next line one" in lines
    assert "> next line two" in lines
    # The only unquoted section markers are the canonical ones.
    assert [line for line in lines if line.startswith("#")] == [
        "# Subject",
        "## Status",
        "## Result",
        "## Next",
    ]


def test_render_blockquotes_blank_lines_inside_scalars():
    content = store.render_content("S", "info", "a\n\nb", None, None, None)
    assert "> \n" not in content
    assert "> a\n>\n> b" in content


def _render_sized_to(total_bytes: int) -> bytes:
    base = len(store.render_content("S", "info", "x", None, None, None).encode("utf-8"))
    return store.render_content(
        "S", "info", "x" * (total_bytes - base + 1), None, None, None
    ).encode("utf-8")


def test_render_rejects_content_over_16kib_instead_of_truncating():
    assert store.MESSAGE_MAX_CONTENT_BYTES == 16384
    assert len(_render_sized_to(16384)) == 16384
    with pytest.raises(ValueError):
        _render_sized_to(16385)


# ---- TTL / expires_at -----------------------------------------------------------


def test_a_message_without_expiry_expires_after_message_ttl_days(monkeypatch):
    monkeypatch.setattr(store, "MESSAGE_TTL_DAYS", 7)
    expires = store.resolve_expires_at("message", "info", None)
    assert timedelta(days=6.9) < expires - datetime.now(timezone.utc) <= timedelta(days=7.1)


def test_an_open_handoff_without_expiry_never_expires():
    assert store.resolve_expires_at("handoff", "in_progress", None) is None
    assert store.resolve_expires_at("handoff", "blocked", None) is None


def test_a_completed_handoff_without_expiry_expires_after_three_days():
    expires = store.resolve_expires_at("handoff", "completed", None)
    assert timedelta(days=2.9) < expires - datetime.now(timezone.utc) <= timedelta(days=3.1)


def test_a_completed_handoff_keeps_an_explicit_expiry():
    soon = datetime.now(timezone.utc) + timedelta(days=10)
    assert store.resolve_expires_at("handoff", "completed", soon.isoformat()) == soon


def test_expires_at_accepts_future_iso_string():
    soon = datetime.now(timezone.utc) + timedelta(days=2)
    assert store.resolve_expires_at("handoff", "in_progress", soon.isoformat()) == soon


def test_expires_at_must_be_in_the_future():
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    with pytest.raises(ValueError):
        store.resolve_expires_at("handoff", "in_progress", past.isoformat())


def test_expires_at_may_be_at_most_thirty_days_out():
    limit = datetime.now(timezone.utc) + timedelta(days=30, minutes=5)
    with pytest.raises(ValueError):
        store.resolve_expires_at("handoff", "in_progress", limit.isoformat())
    ok = datetime.now(timezone.utc) + timedelta(days=29)
    assert store.resolve_expires_at("handoff", "in_progress", ok.isoformat()) == ok


def test_expires_at_rejects_unparseable_and_non_string():
    with pytest.raises(ValueError):
        store.resolve_expires_at("message", "info", "not a date")
    with pytest.raises(ValueError):
        store.resolve_expires_at("handoff", "in_progress", 12345)


# ---- idempotency key ------------------------------------------------------------


def test_idempotency_key_max_128_chars():
    assert store.validate_idempotency_key("  run-1 ") == "run-1"
    assert store.validate_idempotency_key("x" * 128) == "x" * 128
    with pytest.raises(ValueError):
        store.validate_idempotency_key("x" * 129)
    with pytest.raises(ValueError):
        store.validate_idempotency_key("   ")
    assert store.validate_idempotency_key(None) is None


# ---- purpose / status derivation ------------------------------------------------


def test_message_without_scope_requires_info_status():
    with pytest.raises(ValueError):
        store.derive_purpose_and_check_status(None, "in_progress")
    assert store.derive_purpose_and_check_status(None, "info") == "message"


def test_handoff_scope_requires_handoff_status():
    assert store.derive_purpose_and_check_status("repo:github.com/o/r", "blocked") == "handoff"
    for bad in ("info", "done"):
        with pytest.raises(ValueError):
            store.derive_purpose_and_check_status("repo:github.com/o/r", bad)


# ---- public row shape -------------------------------------------------------------


def _stored_row(**overrides):
    now = datetime.now(timezone.utc)
    row = {
        "id": uuid.uuid4(),
        "namespace": "default",
        "purpose": "message",
        "scope": None,
        "subject": "S",
        "subject_key": "s",
        "status": "info",
        "content": "# S",
        "author": "claude-code",
        "sender_key": "sender-key-hash",
        "idempotency_key": "run-1",
        "created_at": now,
        "claimed_at": None,
        "cancelled_at": None,
        "superseded_at": None,
        "expires_at": now + timedelta(days=1),
    }
    row.update(overrides)
    return row


def test_public_row_exposes_only_the_contracted_fields():
    public = store.public_row(_stored_row())
    assert set(public) == {
        "id",
        "namespace",
        "purpose",
        "scope",
        "subject",
        "status",
        "author",
        "created_at",
        "expires_at",
        "content",
    }
    row = _stored_row()
    public = store.public_row(row)
    assert public["id"] == str(row["id"])
    assert public["created_at"] == row["created_at"].isoformat()
    assert public["expires_at"] == row["expires_at"].isoformat()


def test_public_row_of_a_header_only_row_has_no_content_key():
    row = _stored_row()
    del row["content"]
    assert set(store.public_row(row)) == {
        "id",
        "namespace",
        "purpose",
        "scope",
        "subject",
        "status",
        "author",
        "created_at",
        "expires_at",
    }


def test_public_row_renders_a_missing_expiry_as_null():
    assert store.public_row(_stored_row(expires_at=None))["expires_at"] is None


def test_public_row_keeps_the_report_status_and_hides_lifecycle_timestamps():
    claimed = _stored_row(claimed_at=datetime.now(timezone.utc))
    assert store.public_row(claimed)["status"] == "info"
    assert "claimed_at" not in store.public_row(claimed)
    assert "cancelled_at" not in store.public_row(claimed)
    assert "superseded_at" not in store.public_row(claimed)


# ---- next rules -----------------------------------------------------------------


def test_next_rules_by_purpose_and_status():
    store.check_next("message", "info", None)
    store.check_next("message", "info", "optional next")
    store.check_next("handoff", "in_progress", "must be nonblank")
    store.check_next("handoff", "blocked", "must be nonblank")
    store.check_next("handoff", "completed", None)
    with pytest.raises(ValueError):
        store.check_next("handoff", "in_progress", "   ")
    with pytest.raises(ValueError):
        store.check_next("handoff", "in_progress", None)
    with pytest.raises(ValueError):
        store.check_next("handoff", "completed", "completed carries no next")
    with pytest.raises(ValueError):
        store.check_next("message", "info", 42)


def test_next_errors_name_the_next_step_field():
    for args in (
        ("handoff", "in_progress", None),
        ("handoff", "completed", "done"),
        ("message", "info", " "),
    ):
        with pytest.raises(ValueError, match="next_step"):
            store.check_next(*args)
