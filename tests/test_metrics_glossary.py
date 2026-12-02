"""Every public `*_VERSION` constant must appear in the metrics glossary.

The glossary is the one place the paper and the report take definitions from, so a new
version constant that nobody listed would mean results from before and after a rule
change could not be told apart there.
"""

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DESIGN = _ROOT / "evals" / "DESIGN.md"
_HEADING = "## Metrics glossary"


def _glossary_text() -> str:
    text = _DESIGN.read_text()
    start = text.index(_HEADING)
    rest = text[start + len(_HEADING) :]
    next_heading = rest.find("\n## ")
    return rest if next_heading == -1 else rest[:next_heading]


def _version_constants(
    paths: list[Path],
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in paths:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            else:
                continue
            for name in names:
                if name.endswith("_VERSION") and not name.startswith("_"):
                    found[name] = path
    return found


def _source_files() -> list[Path]:
    files = list((_ROOT / "src").rglob("*.py")) + list((_ROOT / "evals").rglob("*.py"))
    return sorted(files)


def test_glossary_section_exists() -> None:
    assert _HEADING in _DESIGN.read_text()


def test_every_version_constant_is_listed() -> None:
    glossary = _glossary_text()
    missing = {
        name: str(path.relative_to(_ROOT))
        for name, path in _version_constants(_source_files()).items()
        if f"`{name}`" not in glossary
    }
    assert not missing, f"add these to the glossary's version table: {missing}"


def test_the_check_notices_an_unlisted_constant(
    tmp_path: Path,
) -> None:
    """The failing side: a constant the glossary does not name is found."""
    module = tmp_path / "m.py"
    module.write_text('NEW_RULE_VERSION = "1"\nOTHER: int = 2\n_PRIVATE_VERSION = 3\n')
    found = _version_constants([module])
    assert set(found) == {"NEW_RULE_VERSION"}
    assert "`NEW_RULE_VERSION`" not in _glossary_text()
