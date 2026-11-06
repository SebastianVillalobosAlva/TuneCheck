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
