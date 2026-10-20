#!/usr/bin/env python3
"""Git hooks that enforce the team rules for every tool, not just Claude Code.

Codex, other agents, and plain terminal use do not run the Claude Code hooks in
.claude/hooks/. These git hooks apply the same rules at commit and push time:

- pre-commit: block commits on main, and block commits that touch files
  outside this checkout's section. `pyproject.toml` and `uv.lock` are allowed
  so `uv add` works; merge commits skip the section check.
- pre-push: block pushes that would update main.

Turn them on once per clone with `git config core.hooksPath .githooks`.
Section `all` is exempt (repo-wide setup only). The section rules live in
.claude/hooks/section_lock.py so both sets of hooks agree.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".claude" / "hooks"))
from section_lock import VALID, is_allowed, owner_of, read_section  # noqa: E402

PROTECTED = "main"
# Every section adds its own dependencies with `uv add`, which rewrites these.
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")
HOW_TO = (
    "Create a branch (`git switch -c <section>/<task>`), commit there, push the "
    "branch, and open a pull request."
)
SET_SECTION = (
    "Set your section with `echo <section> > .claude/section.local` "
    f"(one of {', '.join(VALID)}) or `export TUNECHECK_SECTION=<section>`."
)


def _git(*args: str) -> str:
    """Run a git command in the repo and return its stdout ('' on failure)."""
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def _fail(message: str) -> None:
    """Print the reason and stop the git operation."""
    sys.stderr.write(f"git_guard: {message}\n")
    sys.exit(1)


def _staged_paths() -> list[str]:
    """Return every path the commit adds, changes, deletes, or renames (both names)."""
    output = _git("diff", "--cached", "--name-only", "--no-renames", "-z")
    return [path for path in output.split("\0") if path]


def _pre_commit(section: str) -> None:
    """Block commits on main and commits outside the section."""
    if _git("symbolic-ref", "--quiet", "--short", "HEAD") == PROTECTED:
        _fail(f"blocked commit on {PROTECTED}. {HOW_TO}")
    if section not in VALID:
        shown = f"'{section}'" if section else "not set"
        _fail(f"your section is {shown}. {SET_SECTION}")
    # The path is relative to ROOT, or absolute inside a worktree; joining handles both.
    if (ROOT / _git("rev-parse", "--git-path", "MERGE_HEAD")).exists():
        return  # Merging main into a branch brings in other sections' files.

    outside = [
        path
        for path in _staged_paths()
        if path not in DEPENDENCY_FILES and not is_allowed(path, section)
    ]
    if outside:
        listing = "\n".join(f"  {path}  (belongs to {owner_of(path)})" for path in outside)
        _fail(
            f"this commit touches files outside the {section} section:\n{listing}\n"
            "Unstage them (`git restore --staged <file>`) and describe the change for "
            "that section's owner instead (or open an issue)."
        )


def _pre_push(lines: list[str]) -> None:
    """Block pushes whose remote ref is main. Git passes one line per ref."""
    for line in lines:
        parts = line.split()
        if len(parts) == 4 and parts[2] == f"refs/heads/{PROTECTED}":
            _fail(f"blocked push to {PROTECTED}. {HOW_TO}")


def main() -> None:
    """Dispatch to the hook named on the command line."""
    hook = sys.argv[1] if len(sys.argv) > 1 else ""
    section = read_section(ROOT)
    if section == "all":
        return
    if hook == "pre-commit":
        _pre_commit(section)
    elif hook == "pre-push":
        _pre_push(sys.stdin.read().splitlines())


if __name__ == "__main__":
    main()
