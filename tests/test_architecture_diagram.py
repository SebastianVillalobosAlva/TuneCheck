"""The architecture diagram in docs/img is drawn from its YAML, never edited by hand."""

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "docs" / "img"))

import render_architecture  # noqa: E402


def test_the_committed_diagram_matches_its_yaml() -> None:
    """If this fails, run: uv run python docs/img/render_architecture.py"""
    data = yaml.safe_load(render_architecture.DATA.read_text(encoding="utf-8"))
    svg = render_architecture.OUTPUT.read_text(encoding="utf-8")
    assert render_architecture.render(data) == svg


def _items(*statuses: str) -> list[dict[str, str]]:
    return [{"status": status, "text": "x"} for status in statuses]


def test_a_box_is_in_review_only_when_everything_not_built_is_in_a_pr() -> None:
    assert render_architecture.box_status(_items("pr")) == "In review"
    assert render_architecture.box_status(_items("built", "pr")) == "In review"
    assert render_architecture.box_status(_items("pr", "missing")) == "Not built"
    assert render_architecture.box_status(_items("built", "pr", "missing")) == "Partly built"
    assert render_architecture.box_status(_items("simulated", "pr")) == "Partly built"


def test_a_box_that_hides_its_reviews_says_how_many_there_are() -> None:
    assert render_architecture._in_review_note(_items("pr", "missing", "missing")) == (
        "1 of 3 in review"
    )
    assert render_architecture._in_review_note(_items("built", "pr", "missing")) == (
        "1 of 3 in review"
    )
    assert render_architecture._in_review_note(_items("built", "pr")) is None
    assert render_architecture._in_review_note(_items("missing")) is None
