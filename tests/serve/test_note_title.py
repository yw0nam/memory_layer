"""note_title: a note's header, derived from its text at read time."""

from __future__ import annotations

from memory_base.serve.notes.store import note_title


def test_the_title_is_the_first_line():
    assert note_title("Deploy gate\nThe gate waits for CI.\nMore.") == "Deploy gate"


def test_leading_blank_lines_are_skipped():
    assert note_title("\n  \n\nDeploy gate\nbody") == "Deploy gate"


def test_runs_of_whitespace_collapse():
    assert note_title("Deploy \t  gate   waits") == "Deploy gate waits"


def test_a_long_single_paragraph_is_cut_at_a_space_and_ends_with_an_ellipsis():
    title = note_title("word " * 200)
    assert len(title) <= 161
    assert title.endswith("…")
    assert title == "word " * 31 + "word…"


def test_a_long_text_without_a_space_is_cut_hard_at_160():
    assert note_title("x" * 1000) == "x" * 160 + "…"


def test_a_title_of_exactly_160_chars_is_kept_whole():
    assert note_title("x" * 160) == "x" * 160
