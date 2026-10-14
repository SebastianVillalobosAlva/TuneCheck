"""Run the main-branch guard hook with sample Bash commands.

Each test copies the hooks into a temporary git repo, so the developer's own
section setting and branch never affect the result.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / ".claude" / "hooks"


def _git(
    repo: Path,
    *args: str,
) -> None:
    """Run a git command in repo, failing the test if it fails."""
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _run_hook(
    repo: Path,
    command: str,
    section: str | None = "sandbox",
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Feed one Bash command to the hook as a PreToolUse payload."""
    env = {k: v for k, v in os.environ.items() if k != "TUNECHECK_SECTION"}
    if section is not None:
        env["TUNECHECK_SECTION"] = section
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "cwd": str(cwd or repo),
    }
    return subprocess.run(
        [sys.executable, str(repo / ".claude" / "hooks" / "main_guard.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
    )


def _on_branch(
    repo: Path,
    name: str,
) -> None:
    """Create and check out a new branch."""
    _git(repo, "switch", "-q", "-c", name)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A git repo on main with one commit and a copy of the hooks."""
    root = Path(os.path.realpath(tmp_path)) / "repo"
    hooks = root / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("main_guard.py", "section_lock.py"):
        shutil.copy(HOOKS / name, hooks / name)
    _git(root, "init", "-q", "-b", "main")
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    _git(root, *identity, "commit", "-q", "--allow-empty", "-m", "init")
    return root


def test_commit_on_main_blocked(repo: Path) -> None:
    result = _run_hook(repo, 'git commit -m "change"')
    assert result.returncode == 2
    assert "pull request" in result.stderr


def test_commit_on_branch_allowed(repo: Path) -> None:
    _on_branch(repo, "sandbox/scorer")
    assert _run_hook(repo, 'git add -A && git commit -m "change"').returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git push -u origin HEAD:main",
        "git push origin +feature:refs/heads/main",
        "git push --all origin",
    ],
)
def test_push_to_main_blocked_from_any_branch(
    repo: Path,
    command: str,
) -> None:
    _on_branch(repo, "sandbox/scorer")
    assert _run_hook(repo, command).returncode == 2


@pytest.mark.parametrize("command", ["git push", "git push origin", "git push origin HEAD"])
def test_push_while_on_main_blocked(
    repo: Path,
    command: str,
) -> None:
    assert _run_hook(repo, command).returncode == 2


def test_push_branch_allowed(repo: Path) -> None:
    _on_branch(repo, "sandbox/scorer")
    assert _run_hook(repo, "git push -u origin sandbox/scorer").returncode == 0
    assert _run_hook(repo, "git push").returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "git switch main && git commit -m change",
        "git checkout main && git commit -m change",
        "git switch main; git push",
        "git switch - && git commit -m change",
        "git switch main && cd .claude && git commit -m change",
    ],
)
def test_switch_to_main_then_commit_or_push_blocked(
    repo: Path,
    command: str,
) -> None:
    _on_branch(repo, "sandbox/scorer")  # The previous branch is main, for `git switch -`.
    assert _run_hook(repo, command).returncode == 2


@pytest.mark.parametrize(
    "command",
    [
        "git switch -c sandbox/scorer && git commit -m change",
        "git checkout -b sandbox/scorer && git push -u origin sandbox/scorer",
    ],
)
def test_new_branch_from_main_then_commit_allowed(
    repo: Path,
    command: str,
) -> None:
    assert _run_hook(repo, command).returncode == 0


def test_file_checkout_does_not_change_branch(repo: Path) -> None:
    assert _run_hook(repo, "git checkout -- notes.md && git commit -m x").returncode == 2
    assert _run_hook(repo, "git checkout notes.md && git commit -m x").returncode == 2


def test_cd_and_dash_c_are_followed(
    repo: Path,
    tmp_path: Path,
) -> None:
    elsewhere = Path(os.path.realpath(tmp_path))
    assert _run_hook(repo, f'cd "{repo}" && git commit -m x', cwd=elsewhere).returncode == 2
    assert _run_hook(repo, f'git -C "{repo}" commit -m x', cwd=elsewhere).returncode == 2


def test_env_prefix_and_global_options(repo: Path) -> None:
    assert _run_hook(repo, "GIT_EDITOR=true git -c user.name=x commit").returncode == 2


def test_section_all_is_exempt(repo: Path) -> None:
    result = _run_hook(repo, "git commit -m x && git push origin main", section="all")
    assert result.returncode == 0


def test_unrelated_commands_allowed(repo: Path) -> None:
    for command in ("uv run pytest", "git status", "gh pr create --fill", "echo main"):
        assert _run_hook(repo, command).returncode == 0, command
