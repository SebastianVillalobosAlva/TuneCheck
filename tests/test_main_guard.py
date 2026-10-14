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


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    hooks = root / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("main_guard.py", "section_lock.py"):
        shutil.copy(HOOKS / name, hooks / name)
    git(root, "init", "-q", "-b", "main")
    return root


def run_hook(repo, command, section="sandbox", cwd=None):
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


def on_branch(repo, name):
    git(repo, "switch", "-q", "-c", name)


def test_commit_on_main_blocked(repo):
    result = run_hook(repo, 'git commit -m "change"')
    assert result.returncode == 2
    assert "pull request" in result.stderr


def test_commit_on_branch_allowed(repo):
    on_branch(repo, "sandbox/scorer")
    assert run_hook(repo, 'git add -A && git commit -m "change"').returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git push -u origin HEAD:main",
        "git push origin +feature:refs/heads/main",
        "git push --all origin",
    ],
)
def test_push_to_main_blocked_from_any_branch(repo, command):
    on_branch(repo, "sandbox/scorer")
    assert run_hook(repo, command).returncode == 2


@pytest.mark.parametrize("command", ["git push", "git push origin", "git push origin HEAD"])
def test_push_while_on_main_blocked(repo, command):
    assert run_hook(repo, command).returncode == 2


def test_push_branch_allowed(repo):
    on_branch(repo, "sandbox/scorer")
    assert run_hook(repo, "git push -u origin sandbox/scorer").returncode == 0
    assert run_hook(repo, "git push").returncode == 0


def test_cd_and_dash_c_are_followed(repo, tmp_path):
    elsewhere = Path(os.path.realpath(tmp_path))
    assert run_hook(repo, f'cd "{repo}" && git commit -m x', cwd=elsewhere).returncode == 2
    assert run_hook(repo, f'git -C "{repo}" commit -m x', cwd=elsewhere).returncode == 2


def test_env_prefix_and_global_options(repo):
    assert run_hook(repo, "GIT_EDITOR=true git -c user.name=x commit").returncode == 2


def test_section_all_is_exempt(repo):
    assert run_hook(repo, "git commit -m x && git push origin main", section="all").returncode == 0


def test_unrelated_commands_allowed(repo):
    for command in ("uv run pytest", "git status", "gh pr create --fill", "echo main"):
        assert run_hook(repo, command).returncode == 0, command
