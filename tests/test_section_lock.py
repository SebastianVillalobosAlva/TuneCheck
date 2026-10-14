"""Run the section-lock hook with sample PreToolUse inputs.

Each test copies the hook into a temporary fake repo, so a developer's own
.claude/section.local or TUNECHECK_SECTION never affects the result.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "section_lock.py"


@pytest.fixture
def repo(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    hooks = root / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    shutil.copy(HOOK, hooks / "section_lock.py")
    return root


def run_hook(repo, file_path, section=None, tool="Edit", key="file_path", cwd=None):
    env = {k: v for k, v in os.environ.items() if k != "TUNECHECK_SECTION"}
    if section is not None:
        env["TUNECHECK_SECTION"] = section
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": {key: str(file_path)},
        "cwd": str(cwd or repo),
    }
    return subprocess.run(
        [sys.executable, str(repo / ".claude" / "hooks" / "section_lock.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
    )


def test_allowed_edit_in_own_section(repo):
    result = run_hook(repo, repo / "src/tunecheck/platform/state.py", section="platform")
    assert result.returncode == 0


def test_blocked_edit_in_other_section(repo):
    result = run_hook(repo, repo / "src/tunecheck/audit/report.py", section="platform")
    assert result.returncode == 2
    assert "belongs to audit" in result.stderr
    assert "owner" in result.stderr


def test_contracts_edit_allowed_for_every_section(repo):
    for section in ("platform", "training", "sandbox", "audit"):
        result = run_hook(repo, repo / "src/tunecheck/contracts/run.py", section=section)
        assert result.returncode == 0, section
        result = run_hook(repo, repo / "tests/contracts/test_run.py", section=section)
        assert result.returncode == 0, section


def test_path_traversal_is_normalized(repo):
    sneaky = repo / "src/tunecheck/platform/../audit/report.py"
    result = run_hook(repo, sneaky, section="platform")
    assert result.returncode == 2
    assert "src/tunecheck/audit/report.py" in result.stderr


def test_relative_path_resolved_against_cwd(repo):
    cwd = repo / "src" / "tunecheck" / "platform"
    result = run_hook(repo, "../audit/report.py", section="platform", cwd=cwd)
    assert result.returncode == 2


def test_missing_section_blocks_with_instructions(repo):
    result = run_hook(repo, repo / "src/tunecheck/platform/state.py")
    assert result.returncode == 2
    assert "TUNECHECK_SECTION" in result.stderr
    assert "section.local" in result.stderr


def test_invalid_section_blocks(repo):
    result = run_hook(repo, repo / "src/tunecheck/platform/state.py", section="frontend")
    assert result.returncode == 2
    assert "'frontend'" in result.stderr


def test_section_local_file_fallback(repo):
    (repo / ".claude" / "section.local").write_text("sandbox\n")
    assert run_hook(repo, repo / "workflows/support.yaml").returncode == 0
    assert run_hook(repo, repo / "src/tunecheck/training/train.py").returncode == 2


def test_root_files_need_all(repo):
    for path in (
        "CLAUDE.md",
        "pyproject.toml",
        "docs/workplan.md",
        ".github/workflows/ci.yml",
        ".claude/settings.json",
    ):
        result = run_hook(repo, repo / path, section="audit")
        assert result.returncode == 2, path
        assert "repo-wide setup" in result.stderr


def test_all_can_edit_everything(repo):
    for path in ("CLAUDE.md", "src/tunecheck/audit/report.py", ".claude/settings.json"):
        assert run_hook(repo, repo / path, section="all").returncode == 0, path


def test_files_outside_repo_not_blocked(repo, tmp_path):
    outside = Path(os.path.realpath(tmp_path)) / "elsewhere" / "notes.md"
    assert run_hook(repo, outside).returncode == 0


def test_notebook_path_is_checked(repo):
    notebook = repo / "experiments/probe.ipynb"
    ok = run_hook(repo, notebook, section="audit", tool="NotebookEdit", key="notebook_path")
    assert ok.returncode == 0
    blocked = run_hook(repo, notebook, section="training", tool="NotebookEdit", key="notebook_path")
    assert blocked.returncode == 2


def test_evals_co_owned_by_sandbox_and_audit(repo):
    for section in ("sandbox", "audit"):
        assert run_hook(repo, repo / "evals/harness.py", section=section).returncode == 0
    blocked = run_hook(repo, repo / "evals/harness.py", section="training")
    assert blocked.returncode == 2
    assert "sandbox and audit" in blocked.stderr


def test_platform_owns_benchmarks_and_entry_point(repo):
    for path in ("benchmarks/latency.py", "src/tunecheck/main.py"):
        assert run_hook(repo, repo / path, section="platform").returncode == 0, path
        assert run_hook(repo, repo / path, section="audit").returncode == 2, path


def test_course_deliverables_and_design_docs_shared(repo):
    for path in ("deliverables/paper/main.tex", "docs/architecture.md", "docs/decisions/0002-x.md"):
        assert run_hook(repo, repo / path, section="training").returncode == 0, path
