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
DETACHED = "(detached HEAD)"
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


def _git(
    directory: str,
    *args: str,
) -> str | None:
    """Run a read-only git command in directory; return stdout, or None on failure."""
    try:
        out = subprocess.run(
            ["git", "-C", directory, *args],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _repo_key(directory: str) -> str:
    """Identify the repository a directory belongs to, so subdirectories share state."""
    return _git(directory, "rev-parse", "--show-toplevel") or os.path.realpath(directory)


def _branch(
    directory: str,
    history: dict[str, list[str | None]],
) -> str | None:
    """Return the branch a command would run on, counting earlier switches in the chain."""
    switched = history.get(_repo_key(directory))
    if switched:
        return switched[-1]
    return _git(directory, "symbolic-ref", "--quiet", "--short", "HEAD")


def _previous_branch(
    directory: str,
    history: dict[str, list[str | None]],
) -> str | None:
    """Return the branch `git switch -` would go back to."""
    switched = history.get(_repo_key(directory))
    if switched and len(switched) >= 2:
        return switched[-2]
    return _git(directory, "rev-parse", "--abbrev-ref", "@{-1}")


def _switch_target(
    sub: str,
    args: list[str],
    directory: str,
    history: dict[str, list[str | None]],
) -> str | None:
    """Return the branch a `git switch` or `git checkout` moves to, or None if it stays put."""
    if sub == "switch":
        create = {"-c", "-C", "--create", "--force-create", "--orphan"}
    elif sub == "checkout" and "--" not in args:
        create = {"-b", "-B", "--orphan"}
    else:
        return None  # Not a branch change (`checkout -- file` restores files only).

    positional = []
    for i, arg in enumerate(args):
        if arg in create and i + 1 < len(args):
            return args[i + 1]
        if arg in ("-d", "--detach"):
            return DETACHED
        if arg == "-" or not arg.startswith("-"):
            positional.append(arg)  # A lone "-" means the previous branch.
    if not positional:
        return None
    target = positional[0]
    if target == "-":
        return _previous_branch(directory, history)
    is_branch = target == PROTECTED or (
        _git(directory, "rev-parse", "--verify", "--quiet", f"refs/heads/{target}") is not None
    )
    if sub == "switch" or is_branch:
        return target
    return None  # `checkout <file or commit>`: the branch does not change.


def _targets_main(
    refspec: str,
    directory: str,
    history: dict[str, list[str | None]],
) -> bool:
    """Return True if a push refspec would update the protected branch."""
    dest = refspec.lstrip("+").split(":")[-1]
    if dest in ("HEAD", "@"):
        return _branch(directory, history) == PROTECTED
    return dest in (PROTECTED, f"refs/heads/{PROTECTED}")


def _check(
    tokens: list[str],
    cwd: str,
    history: dict[str, list[str | None]],
) -> str | None:
    """Return a block message for one simple command, or None to allow it.

    Branch switches are recorded in history so later commands in the same chain
    are checked against the branch they will actually run on.
    """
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

    target = _switch_target(sub, args, directory, history)
    if target is not None:
        key = _repo_key(directory)
        if key not in history:
            history[key] = [_branch(directory, history)]
        history[key].append(target)
        return None

    if sub == "commit":
        if _branch(directory, history) == PROTECTED:
            return f"main_guard: blocked `git commit` on {PROTECTED}. {HOW_TO}"
        return None
    if sub != "push":
        return None

    if "--all" in args or "--mirror" in args:
        return f"main_guard: blocked `git push --all/--mirror`, which pushes {PROTECTED}. {HOW_TO}"
    refspecs = [a for a in args if not a.startswith("-")][1:]  # First positional is the remote.
    if refspecs:
        if any(_targets_main(r, directory, history) for r in refspecs):
            return f"main_guard: blocked `git push` to {PROTECTED}. {HOW_TO}"
        return None
    if _branch(directory, history) == PROTECTED:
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

    history: dict[str, list[str | None]] = {}
    for tokens in _segments(command):
        if tokens[0] == "cd" and len(tokens) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(tokens[1]))
            continue
        message = _check(tokens, cwd, history)
        if message:
            _block(message)
    sys.exit(0)


if __name__ == "__main__":
    main()
