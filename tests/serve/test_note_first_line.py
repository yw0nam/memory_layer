"""A note's first line is its title, so a save refuses one longer than the title limit."""

from __future__ import annotations

import pytest

from memory_base.serve.notes.store import TITLE_MAX_CHARS, build_note_row

NOW = 1_700_000_000.0


def test_a_note_whose_first_line_exceeds_the_title_limit_is_refused():
    content = "x" * (TITLE_MAX_CHARS + 1) + "\n- body"
    with pytest.raises(ValueError, match=f"first line exceeds {TITLE_MAX_CHARS} chars"):
        build_note_row(content, "work", ["test"], NOW, author="claude-code")


def test_a_single_paragraph_note_longer_than_the_title_limit_is_refused():
    with pytest.raises(ValueError, match="first line"):
        build_note_row("word " * 40, "work", ["test"], NOW, author="claude-code")


def test_a_short_first_line_with_a_long_body_is_stored():
    content = "Subject, 2026-11-30, memory_layer:\n" + "- detail line\n" * 50
    assert build_note_row(content, "work", ["test"], NOW, author="claude-code")["id"]


def test_the_limit_counts_the_collapsed_first_non_empty_line():
    at_limit = "\n\n" + "a" * (TITLE_MAX_CHARS - 2) + "   b\nbody"
    assert build_note_row(at_limit, "work", ["test"], NOW, author="claude-code")["id"]
    with pytest.raises(ValueError, match="first line"):
        build_note_row("a" * TITLE_MAX_CHARS + " b", "work", ["test"], NOW, author="claude-code")
