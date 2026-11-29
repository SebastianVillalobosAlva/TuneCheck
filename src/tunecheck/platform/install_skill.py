"""Install the TuneCheck skill for Claude Code or Codex, and print how to register the server.

Decision record 0006: the skill (deploy/skill/tunecheck/SKILL.md) teaches a coding
agent to run TuneCheck through the five MCP tools, and to show the person the
command to type for every approval. This copies it where the client looks for
skills, and prints the command that registers the MCP server, either on this
machine with the fakes (no GPU) or on the GPU VM over SSH:

    uv run python -m tunecheck.platform.install_skill --client claude
    uv run python -m tunecheck.platform.install_skill --print-mcp
    uv run python -m tunecheck.platform.install_skill --print-mcp \\
        --vm exouser@gpu-vm --remote-repo /home/exouser/tunecheck --served-run run.json

It never registers the server itself or touches the client's settings: the
person runs the printed command. It refuses to overwrite a skill that differs
from this one unless given --force, so a local edit is not lost silently.
"""

import argparse
import logging
import shlex
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_NAME = "tunecheck"
SKILL_FILE = REPO_ROOT / "deploy" / "skill" / SKILL_NAME / "SKILL.md"
SERVER_NAME = "tunecheck"
# Where each client looks for a user's skills, relative to the home folder.
SKILL_DIRS: dict[str, Path] = {
    "claude": Path(".claude") / "skills",
    "codex": Path(".codex") / "skills",
}


def skill_destination(
    client: str,
    home: Path,
) -> Path:
    """The SKILL.md path a client reads the TuneCheck skill from.

    Args:
        client: "claude" or "codex".
        home: The user's home folder.

    Raises:
        ValueError: If the client is not one of SKILL_DIRS.
    """
    if client not in SKILL_DIRS:
        raise ValueError(f"client must be one of {sorted(SKILL_DIRS)}, got {client!r}")
    return home / SKILL_DIRS[client] / SKILL_NAME / "SKILL.md"


def install_skill(
    destination: Path,
    source: Path = SKILL_FILE,
    force: bool = False,
) -> bool:
    """Copy the skill to destination.

    Args:
        destination: The SKILL.md path to write.
        source: The skill to copy.
        force: Overwrite a different file already there.

    Returns:
        True if it wrote the file, False if the same skill was already there.

    Raises:
        FileExistsError: If a different file is there and force is False.
    """
    text = source.read_text()
    if destination.is_file():
        if destination.read_text() == text:
            return False
        if not force:
            raise FileExistsError(
                f"{destination} differs from {source}; pass --force to replace it"
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)
    return True


def server_command(
    vm: str | None = None,
    remote_repo: str | None = None,
    served_run: str | None = None,
    repo: Path = REPO_ROOT,
) -> list[str]:
    """The command a client runs to start TuneCheck's MCP server over stdio.

    Without vm, it runs here on the fakes: no GPU, and nothing it makes is a
    result. With vm, it runs on the GPU VM over SSH on a served run file, so no
    port is opened (decision records 0004 and 0006).

    Args:
        vm: The SSH host of the GPU VM, such as "exouser@gpu-vm", or None.
        remote_repo: The TuneCheck checkout on the VM. Required with vm.
        served_run: The served run file on the VM, relative to remote_repo or
            absolute. Required with vm.
        repo: This checkout, for the local command.

    Raises:
        ValueError: If vm is given without remote_repo and served_run, or they
            are given without vm.
    """
    remote = (remote_repo, served_run)
    if vm is None:
        if any(remote):
            raise ValueError("--remote-repo and --served-run need --vm")
        database = repo / "runs" / "tunecheck.db"
        return [
            *("uv", "run", "--project", str(repo), "python", "-m", "tunecheck.platform.mcp_server"),
            *("--db", str(database), "--fake-run"),
        ]
    if remote_repo is None or served_run is None:
        raise ValueError("--vm needs --remote-repo and --served-run")
    # The remote shell starts in the home folder, so a relative run file is the repo's.
    run_file = str(PurePosixPath(remote_repo) / served_run)
    on_vm = [
        *("uv", "run", "--project", remote_repo, "python", "-m", "tunecheck.platform.mcp_server"),
        *("--db", f"{remote_repo}/runs/tunecheck.db", "--served-run", run_file),
    ]
    # ssh joins its arguments into one string for the remote shell, so quote it once here.
    return ["ssh", vm, shlex.join(on_vm)]


def register_command(
    client: str,
    command: list[str],
) -> str:
    """The shell command the person runs to register the server with their client."""
    if client not in SKILL_DIRS:
        raise ValueError(f"client must be one of {sorted(SKILL_DIRS)}, got {client!r}")
    return shlex.join([client, "mcp", "add", SERVER_NAME, "--", *command])


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install the TuneCheck skill")
    parser.add_argument("--client", choices=sorted(SKILL_DIRS), default="claude")
    parser.add_argument("--home", type=Path, default=Path.home(), help="Install under this home")
    parser.add_argument("--force", action="store_true", help="Replace a different skill file")
    parser.add_argument(
        "--print-mcp", action="store_true", help="Only print the server registration command"
    )
    parser.add_argument("--vm", help="SSH host of the GPU VM, for real runs")
    parser.add_argument("--remote-repo", help="The TuneCheck checkout on the VM")
    parser.add_argument("--served-run", help="The served run file on the VM")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    """Install the skill (unless --print-mcp), then print how to register the server."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    try:
        command = server_command(args.vm, args.remote_repo, args.served_run)
        if not args.print_mcp:
            destination = skill_destination(args.client, args.home)
            wrote = install_skill(destination, force=args.force)
            logger.info(f"{'installed' if wrote else 'already up to date'}: {destination}")
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
    # The one thing on stdout, so it can be copied or piped.
    print(register_command(args.client, command))


if __name__ == "__main__":
    main()
