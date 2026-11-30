"""Install the TuneCheck skill for Claude Code or Codex, and print how to register the server.

Decision record 0006: the skill (deploy/skill/tunecheck/SKILL.md) teaches a coding
agent to run TuneCheck through the six MCP tools, and to show the person the
command to type for every approval. This copies it where the client looks for
skills, and prints the command that registers the MCP server, either on this
machine with the fakes (no GPU) or on the GPU VM over SSH:

    uv run python -m tunecheck.platform.install_skill --client claude
    uv run python -m tunecheck.platform.install_skill --print-mcp
    uv run python -m tunecheck.platform.install_skill --print-mcp \\
        --vm exouser@gpu-vm --remote-repo /home/exouser/tunecheck --served-run run.json

It never registers the server itself or touches the client's settings: the
person runs the printed command. For Claude Code the command registers the
server for the user (--scope user), like the skill, so the tools are there in
every project. Beside the skill it saves the hash of what it installed: an
untouched older copy is replaced on the next install, and a copy edited since
is refused unless given --force, so a local edit is not lost silently.

Codex stops an MCP tool call after 60 seconds by default (`tool_timeout_sec`),
and `codex mcp add` has no flag to change it, while start_run blocks for
minutes on a GPU. For --client codex the installer also prints, on stderr, the
config.toml lines that raise it. Claude Code's default is about 28 hours.
"""

import argparse
import hashlib
import logging
import os
import shlex
import sys
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_NAME = "tunecheck"
SKILL_FILE = REPO_ROOT / "deploy" / "skill" / SKILL_NAME / "SKILL.md"
SERVER_NAME = "tunecheck"
# Beside the installed SKILL.md: the SHA-256 of the text this installer wrote.
INSTALLED_HASH_FILE = ".tunecheck-installed.sha256"
# Where each client looks for a user's skills, relative to the home folder.
SKILL_DIRS: dict[str, Path] = {
    "claude": Path(".claude") / "skills",
    "codex": Path(".codex") / "skills",
}
# Seconds Codex lets one tool call run. Its default, 60, stops start_run on a GPU.
CODEX_TOOL_TIMEOUT_S = 3600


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


def _sha256(
    text: str,
) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def install_skill(
    destination: Path,
    source: Path = SKILL_FILE,
    force: bool = False,
) -> bool:
    """Copy the skill to destination, replacing an untouched older copy.

    A copy that still matches the hash this installer saved when it wrote it is
    an older version nobody edited, and is replaced. A copy that differs from
    that hash, or that has no saved hash, was changed by hand (or put there by
    something else), and is kept unless force is True.

    Args:
        destination: The SKILL.md path to write.
        source: The skill to copy.
        force: Replace a copy that was edited by hand.

    Returns:
        True if it wrote the file, False if the same skill was already there.

    Raises:
        FileExistsError: If an edited copy is there and force is False.
    """
    text = source.read_text(encoding="utf-8")
    hash_file = destination.parent / INSTALLED_HASH_FILE
    if destination.is_file():
        current = destination.read_text(encoding="utf-8")
        if current == text:
            hash_file.write_text(_sha256(text), encoding="utf-8")
            return False
        saved = hash_file.read_text(encoding="utf-8").strip() if hash_file.is_file() else None
        if saved != _sha256(current) and not force:
            raise FileExistsError(
                f"{destination} was edited since it was installed; pass --force to replace it"
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    hash_file.write_text(_sha256(text), encoding="utf-8")
    return True


def ssh_address(
    value: str,
) -> str:
    """Return value if it can be an SSH address, for argparse's type= and the checks here.

    The MCP server's --ssh-host uses this same check, so the address the installer
    passes is always one the server accepts.

    Raises:
        argparse.ArgumentTypeError: If it is empty, holds whitespace, or starts with
            "-", which ssh would read as an option.
    """
    if not value or value.startswith("-") or any(c.isspace() for c in value):
        raise argparse.ArgumentTypeError(
            f"must be an SSH address such as exouser@gpu-vm, got {value!r}"
        )
    return value


def _check_vm_settings(
    vm: str,
    remote_repo: str,
    served_run: str,
) -> None:
    """Refuse VM settings that would build a command that cannot work, naming each.

    A path under this laptop's home folder is allowed but logged: a laptop shell
    expands an unquoted ~ to the laptop's home before the installer sees it.
    """
    try:
        ssh_address(vm)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(f"--vm {exc}") from None
    # A leading ~ is never expanded: the path reaches the VM's shell quoted.
    if not remote_repo.startswith("/"):
        raise ValueError(
            f"--remote-repo must be the absolute path of the checkout on the VM, such as "
            f"/home/exouser/tunecheck, got {remote_repo!r}"
        )
    if not served_run.strip() or served_run.startswith("~"):
        raise ValueError(
            f"--served-run must be the run file, relative to --remote-repo or absolute "
            f"on the VM, got {served_run!r}"
        )
    home = str(Path.home())
    for name, value in (("--remote-repo", remote_repo), ("--served-run", served_run)):
        if value == home or value.startswith(home + "/"):
            logger.warning(
                f"{name} {value} is under this laptop's home folder: if you typed ~, your "
                f"shell expanded it here. Give the path on the VM, such as /home/exouser/..."
            )


def server_command(
    vm: str | None = None,
    remote_repo: str | None = None,
    served_run: str | None = None,
    repo: Path = REPO_ROOT,
) -> list[str]:
    """The command a client runs to start TuneCheck's MCP server over stdio.

    Without vm, it runs here on the fakes, with its own database (runs/mcp-fake/),
    so fake runs never share history with real ones: no GPU, and nothing it makes is
    a result. With vm, it runs on the GPU VM over SSH on a served run file, so no
    port is opened (decision records 0004 and 0006). The SSH command:
    - fails at once instead of waiting at a password or host-key prompt nobody can
      answer (-o BatchMode=yes), and sends no terminal (-T: stdio carries MCP);
    - runs the server in a login shell (bash -lc), which reads ~/.bash_profile, or
      else ~/.profile, where uv's installer adds its PATH line; a plain ssh command
      reads neither. Login scripts must print nothing, since stdout carries MCP;
    - passes --ssh-host, so every approval comes with the ready `ssh -t` line.

    Args:
        vm: The SSH address of the GPU VM, such as "exouser@gpu-vm", or None.
        remote_repo: The checkout's absolute path on the VM. Required with vm.
        served_run: The served run file on the VM, relative to remote_repo or
            absolute. Required with vm.
        repo: This checkout, for the local command.

    Raises:
        ValueError: If vm is given without remote_repo and served_run, they are
            given without vm, or a setting cannot work (see _check_vm_settings).
    """
    remote = (remote_repo, served_run)
    if vm is None:
        if any(value is not None for value in remote):
            raise ValueError("--remote-repo and --served-run need --vm")
        database = repo / "runs" / "mcp-fake" / "tunecheck.db"
        return [
            *("uv", "run", "--project", str(repo), "python", "-m", "tunecheck.platform.mcp_server"),
            *("--db", str(database), "--fake-run"),
        ]
    if remote_repo is None or served_run is None:
        raise ValueError("--vm needs --remote-repo and --served-run")
    _check_vm_settings(vm, remote_repo, served_run)
    # The remote shell starts in the home folder, so a relative run file is the repo's.
    repo_on_vm = PurePosixPath(remote_repo)
    run_file = str(repo_on_vm / served_run)
    database = str(repo_on_vm / "runs" / "tunecheck.db")
    on_vm = [
        *("uv", "run", "--project", remote_repo, "python", "-m", "tunecheck.platform.mcp_server"),
        *("--db", database, "--served-run", run_file),
        *("--ssh-host", vm),
    ]
    # ssh joins its arguments into one string for the remote shell: quote it once there.
    login_shell = shlex.join(["bash", "-lc", shlex.join(on_vm)])
    return ["ssh", "-T", "-o", "BatchMode=yes", vm, login_shell]


def register_command(
    client: str,
    command: list[str],
) -> str:
    """The shell command the person runs to register the server with their client."""
    if client not in SKILL_DIRS:
        raise ValueError(f"client must be one of {sorted(SKILL_DIRS)}, got {client!r}")
    # Claude Code registers a server for one folder unless told otherwise; the skill is
    # installed for the user, so the server must be too. Codex's servers are user-wide.
    scope = ["--scope", "user"] if client == "claude" else []
    return shlex.join([client, "mcp", "add", *scope, SERVER_NAME, "--", *command])


def codex_timeout_note(
    codex_home: str | None = None,
) -> str:
    """How a Codex user raises the tool timeout so start_run is not cut off at 60 s.

    Args:
        codex_home: $CODEX_HOME, where Codex keeps config.toml; None means ~/.codex.

    Returns:
        The note, naming the config.toml codex mcp add writes to.
    """
    config_toml = f"{codex_home}/config.toml" if codex_home else "~/.codex/config.toml"
    # codex mcp add writes the [mcp_servers.tunecheck] table. Directly below its header
    # is always inside it; a second copy of the header would be invalid TOML, and a line
    # at the end of the file lands in whatever table comes last.
    return (
        "Codex stops a tool call after 60 s by default, and start_run can take much longer.\n"
        f"After running the command above, open {config_toml} and add this line\n"
        f"directly below the [mcp_servers.{SERVER_NAME}] line it wrote:\n\n"
        f"tool_timeout_sec = {CODEX_TOOL_TIMEOUT_S}\n\n"
        "Add it again whenever you run codex mcp add for tunecheck again.\n"
    )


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
    parser.add_argument("--vm", type=ssh_address, help="SSH address of the GPU VM, for real runs")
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
    except (ValueError, OSError) as exc:  # FileExistsError is an OSError.
        raise SystemExit(str(exc)) from None
    # The one thing on stdout, so it can be copied or piped.
    print(register_command(args.client, command), flush=True)
    if args.client == "codex":
        print(codex_timeout_note(os.environ.get("CODEX_HOME")), file=sys.stderr)


if __name__ == "__main__":
    main()
