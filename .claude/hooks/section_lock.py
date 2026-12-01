#!/usr/bin/env python3
"""PreToolUse hook: only allow file edits inside this session's section.

The section comes from TUNECHECK_SECTION, falling back to the one-line file
.claude/section.local. Exit 0 allows the edit; exit 2 blocks it and the
stderr message is shown to Claude as the reason.

Only the file-editing tools are checked. Writes made through shell commands
are not caught here; CI and code-owner review are the backstop.
"""

import json
import os
import sys
from pathlib import Path

# Every section may edit these. Contract changes still need review from every
# section that uses the schema; the course deliverables are written together.
SHARED = (
    "src/tunecheck/contracts/",
    "tests/contracts/",
    "src/tunecheck/agent_model/",
    "tests/agent_model/",
    "deliverables/",
    "docs/architecture.md",
    "docs/decisions/",
    "docs/img/",
)

SECTIONS = {
    "platform": (
        "src/tunecheck/platform/",
        "src/tunecheck/main.py",
        "deploy/",
        "benchmarks/",
        "tests/platform/",
    ),
    "training": ("src/tunecheck/training/", "tests/training/"),
    "sandbox": (
        "src/tunecheck/sandbox/",
        "workflows/",
        "suites/",
        "evals/",
        "tests/sandbox/",
    ),
    "audit": ("src/tunecheck/audit/", "experiments/", "evals/", "tests/audit/"),
}

VALID = sorted(SECTIONS) + ["all"]

# Marks the root of a TuneCheck checkout (main repo or a worktree).
MARKER = Path(".claude") / "hooks" / "section_lock.py"


def _block(message: str) -> None:
    """Write the reason to stderr and exit with the blocking code."""
    sys.stderr.write(message + "\n")
    sys.exit(2)


def _find_root(target: Path) -> Path | None:
    """Return the nearest ancestor of target that is a TuneCheck checkout."""
    for parent in target.parents:
        if (parent / MARKER).is_file():
            return parent
    return None


def read_section(root: Path) -> str:
    """Read the session's section from the environment or .claude/section.local.

    Args:
        root: Root of the TuneCheck checkout.

    Returns:
        The lowercased section name, or an empty string if none is set.
    """
    value = os.environ.get("TUNECHECK_SECTION", "").strip()
    if not value:
        try:
            lines = (root / ".claude" / "section.local").read_text().splitlines()
            value = lines[0].strip() if lines else ""
        except OSError:
            value = ""
    return value.lower()


def owner_of(rel: str) -> str:
    """Name the section or sections a repo-relative path belongs to.

    Args:
        rel: Path relative to the repo root, with forward slashes.

    Returns:
        The owning section names, or a note that the path is repo-wide setup.
    """
    owners = [name for name, prefixes in SECTIONS.items() if rel.startswith(prefixes)]
    if owners:
        return " and ".join(owners)
    return "repo-wide setup (only editable with TUNECHECK_SECTION=all)"


def is_allowed(
    rel: str,
    section: str,
) -> bool:
    """Return True if a session in this section may change this path.

    Args:
        rel: Path relative to the repo root, with forward slashes.
        section: A valid section name, or "all".

    Returns:
        Whether the path is inside the section, a shared area, or the section is "all".
    """
    if section == "all":
        return True
    return rel.startswith(SECTIONS[section] + SHARED)


def main() -> None:
    """Allow or block one Edit, Write, MultiEdit, or NotebookEdit call."""
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        _block("section_lock: could not parse hook input; blocking to be safe.")

    tool_input = payload.get("tool_input") or {}
    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not raw:
        _block("section_lock: no file path in tool input; blocking to be safe.")

    # Resolve relative paths, '..', and symlinks before checking anything.
    cwd = payload.get("cwd") or os.getcwd()
    target = Path(os.path.realpath(os.path.join(cwd, os.path.expanduser(raw))))

    root = _find_root(target)
    if root is None:
        sys.exit(0)  # Outside the repo: not our concern.

    rel = target.relative_to(root).as_posix()
    section = read_section(root)

    if section not in VALID:
        shown = f"'{section}'" if section else "not set"
        _block(
            f"section_lock: blocked edit to {rel}. The section is {shown}. "
            f"Set it to one of {', '.join(VALID)} with "
            "`export TUNECHECK_SECTION=<section>` before starting Claude Code, "
            "or put the section name on one line in .claude/section.local."
        )

    if is_allowed(rel, section):
        sys.exit(0)

    _block(
        f"section_lock: blocked edit to {rel}. It belongs to {owner_of(rel)}, "
        f"but this session is working in the {section} section. Do not edit it "
        "here; describe the change so that section's owner can make it "
        "(or open an issue)."
    )


if __name__ == "__main__":
    main()
