#!/usr/bin/env python3
"""PreToolUse hook: stop Claude sessions from committing or pushing to main.

Checks Bash commands for `git commit` while on main and for `git push` that
targets main. Section `all` is exempt (repo-wide setup only). Exit 0 allows
the command; exit 2 blocks it and the stderr message is shown to Claude.

This is a best-effort guard for Claude sessions, not a security boundary:
it parses common command shapes and cannot see commands run outside Claude.
"""

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from section_lock import read_section  # noqa: E402

PROTECTED = "main"
PUNCTUATION = ";&|()\n"
# Git global options that take a value as the next argument.
GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}

HOW_TO = (
    "Create a branch (`git switch -c <section>/<task>`), commit there, "
    "push the branch, and open a pull request (`gh pr create`)."
)


def _block(message: str) -> None:
    """Write the reason to stderr and exit with the blocking code."""
    sys.stderr.write(message + "\n")
    sys.exit(2)


def _segments(command: str) -> Iterator[list[str]]:
    """Split a shell command into simple commands at ;, &&, ||, |, and newlines."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=PUNCTUATION)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    current: list[str] = []
    try:
        for token in lexer:
            if set(token) <= set(PUNCTUATION):
                if current:
                    yield current
                current = []
            else:
                current.append(token)
    except ValueError:
        pass  # Unbalanced quotes: check what was parsed so far.
    if current:
        yield current


def _current_branch(directory: str) -> str | None:
    """Return the checked-out branch in directory, or None if unknown."""
    try:
        out = subprocess.run(
            ["git", "-C", directory, "symbolic-ref", "--quiet", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _targets_main(
    refspec: str,
    directory: str,
) -> bool:
    """Return True if a push refspec would update the protected branch."""
    dest = refspec.lstrip("+").split(":")[-1]
    if dest in ("HEAD", "@"):
        return _current_branch(directory) == PROTECTED
    return dest in (PROTECTED, f"refs/heads/{PROTECTED}")


def _check(
    tokens: list[str],
    cwd: str,
) -> str | None:
    """Return a block message for one simple command, or None to allow it."""
    while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
        tokens = tokens[1:]  # Skip VAR=value prefixes.
    if not tokens or os.path.basename(tokens[0]) != "git":
        return None

    directory = cwd
    i = 1
    while i < len(tokens) and tokens[i].startswith("-"):
        if tokens[i] in GIT_VALUE_OPTS and i + 1 < len(tokens):
            if tokens[i] == "-C":
                directory = os.path.join(directory, tokens[i + 1])
            i += 2
        else:
            i += 1
    if i >= len(tokens):
        return None
    sub, args = tokens[i], tokens[i + 1 :]

    if sub == "commit":
        if _current_branch(directory) == PROTECTED:
            return f"main_guard: blocked `git commit` on {PROTECTED}. {HOW_TO}"
        return None
    if sub != "push":
        return None

    if "--all" in args or "--mirror" in args:
        return f"main_guard: blocked `git push --all/--mirror`, which pushes {PROTECTED}. {HOW_TO}"
    refspecs = [a for a in args if not a.startswith("-")][1:]  # First positional is the remote.
    if refspecs:
        if any(_targets_main(r, directory) for r in refspecs):
            return f"main_guard: blocked `git push` to {PROTECTED}. {HOW_TO}"
        return None
    if _current_branch(directory) == PROTECTED:
        return f"main_guard: blocked `git push` from {PROTECTED}. {HOW_TO}"
    return None


def main() -> None:
    """Allow or block one Bash command."""
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        sys.exit(0)  # Unknown input shape: this guard fails open; the section lock does not.

    command = (payload.get("tool_input") or {}).get("command") or ""
    cwd = payload.get("cwd") or os.getcwd()
    root = Path(__file__).resolve().parents[2]
    if read_section(root) == "all":
        sys.exit(0)

    for tokens in _segments(command):
        if tokens[0] == "cd" and len(tokens) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(tokens[1]))
            continue
        message = _check(tokens, cwd)
        if message:
            _block(message)
    sys.exit(0)


if __name__ == "__main__":
    main()
