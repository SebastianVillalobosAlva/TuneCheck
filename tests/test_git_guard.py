"""Run real git commits and pushes through the team git hooks in .githooks/.

Each test builds a temporary repo with a copy of the hooks and a bare repo as
its remote, so the developer's own section, branch, and remotes never matter.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@t")


def _git(
    repo: Path,
    *args: str,
    section: str | None = "all",
) -> subprocess.CompletedProcess[str]:
    """Run git in repo with the given section, without failing the test on error."""
    env = {k: v for k, v in os.environ.items() if k != "TUNECHECK_SECTION"}
    if section is not None:
        env["TUNECHECK_SECTION"] = section
    return subprocess.run(
        ["git", "-C", str(repo), *IDENTITY, *args],
        capture_output=True,
        text=True,
        env=env,
    )


def _commit_file(
    repo: Path,
    rel: str,
    section: str | None,
) -> subprocess.CompletedProcess[str]:
    """Write a file, stage it, and try to commit it as the given section."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{rel}\n")
    _git(repo, "add", rel)
    return _git(repo, "commit", "-q", "-m", f"change {rel}", section=section)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo on main with one commit, the hooks turned on, and a bare remote."""
    root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / ".githooks", root / ".githooks")
    (root / ".claude" / "hooks").mkdir(parents=True)
    shutil.copy(REPO_ROOT / ".claude" / "hooks" / "section_lock.py", root / ".claude" / "hooks")
    _git(tmp_path, "init", "-q", "--bare", "remote.git")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "core.hooksPath", ".githooks")
    _git(root, "remote", "add", "origin", str(tmp_path / "remote.git"))
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init", section="all")
    _git(root, "push", "-q", "origin", "main", section="all")
    return root


def test_commit_on_main_blocked(repo: Path) -> None:
    result = _commit_file(repo, "workflows/support.yaml", section="sandbox")
    assert result.returncode != 0
    assert "blocked commit on main" in result.stderr


def test_commit_in_own_section_allowed(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "sandbox/scorer")
    assert _commit_file(repo, "workflows/support.yaml", section="sandbox").returncode == 0


def test_commit_in_other_section_blocked(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "sandbox/scorer")
    result = _commit_file(repo, "src/tunecheck/audit/report.py", section="sandbox")
    assert result.returncode != 0
    assert "src/tunecheck/audit/report.py" in result.stderr
    assert "belongs to audit" in result.stderr


def test_shared_paths_allowed(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "platform/contracts")
    result = _commit_file(repo, "src/tunecheck/contracts/run.py", section="platform")
    assert result.returncode == 0


def test_dependency_files_allowed_for_every_section(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "audit/modellens")
    assert _commit_file(repo, "pyproject.toml", section="audit").returncode == 0
    assert _commit_file(repo, "uv.lock", section="audit").returncode == 0
    assert _commit_file(repo, "README.md", section="audit").returncode != 0


def test_deleting_another_sections_file_blocked(repo: Path) -> None:
    _commit_file(repo, "src/tunecheck/audit/report.py", section="all")
    _git(repo, "switch", "-q", "-c", "training/cleanup")
    _git(repo, "rm", "-q", "src/tunecheck/audit/report.py")
    result = _git(repo, "commit", "-q", "-m", "remove", section="training")
    assert result.returncode != 0


def test_missing_section_blocked_with_instructions(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "someone/work")
    result = _commit_file(repo, "workflows/support.yaml", section=None)
    assert result.returncode != 0
    assert "section.local" in result.stderr


def test_merging_main_into_a_branch_allowed(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "sandbox/scorer")
    _commit_file(repo, "workflows/support.yaml", section="sandbox")
    _git(repo, "switch", "-q", "main")
    _commit_file(repo, "src/tunecheck/audit/report.py", section="all")
    _git(repo, "switch", "-q", "sandbox/scorer")
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "main", section="sandbox")
    assert _git(repo, "commit", "-q", "-m", "merge main", section="sandbox").returncode == 0
    parents = _git(repo, "log", "-1", "--format=%P").stdout.split()
    assert len(parents) == 2  # A real merge commit that brought in the audit file.


def test_push_to_main_blocked(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "sandbox/scorer")
    _commit_file(repo, "workflows/support.yaml", section="sandbox")
    result = _git(repo, "push", "-q", "origin", "HEAD:main", section="sandbox")
    assert result.returncode != 0
    assert "blocked push to main" in result.stderr


def test_push_branch_allowed(repo: Path) -> None:
    _git(repo, "switch", "-q", "-c", "sandbox/scorer")
    _commit_file(repo, "workflows/support.yaml", section="sandbox")
    result = _git(repo, "push", "-q", "-u", "origin", "sandbox/scorer", section="sandbox")
    assert result.returncode == 0


def test_section_all_is_exempt(repo: Path) -> None:
    assert _commit_file(repo, "pyproject.toml", section="all").returncode == 0
    assert _git(repo, "push", "-q", "origin", "main", section="all").returncode == 0
