"""The TuneCheck skill and its installer (decision record 0006).

The skill is a prompt, so these tests check that it stays true to the server it
teaches: the same five tools, the same result fields, every choice a person can
make, and the rule that the agent never types a decision itself.
"""

import asyncio
import shlex
from pathlib import Path

import pytest
from mcp import Client

from tunecheck.platform import install_skill as installer
from tunecheck.platform.install_skill import (
    SKILL_FILE,
    install_skill,
    register_command,
    server_command,
    skill_destination,
)
from tunecheck.platform.integration import fake_run_handlers
from tunecheck.platform.mcp_server import (
    DECIDED_BY_PLACEHOLDER,
    FAKE_MODE,
    TuneCheckTools,
    build_server,
)
from tunecheck.platform.states import TERMINAL_STATES, WAITING_STATES

SKILL = SKILL_FILE.read_text()


def _frontmatter(text: str) -> dict[str, str]:
    """The skill's name and description, from the block between the first two --- lines."""
    lines = text.split("\n")
    assert lines[0] == "---"
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        key, _, value = line.partition(": ")
        fields[key] = value
    return fields


@pytest.fixture
def tools(tmp_path: Path) -> TuneCheckTools:
    runs_dir = tmp_path / "runs"
    return TuneCheckTools(
        runs_dir / "runs.db",
        runs_dir,
        lambda: fake_run_handlers(runs_dir),
        ("--fake-run",),
        FAKE_MODE,
    )


# The skill matches the server it teaches


def test_the_skill_has_the_name_and_a_description_a_client_can_load() -> None:
    fields = _frontmatter(SKILL)
    assert set(fields) == {"name", "description"}
    assert fields["name"] == "tunecheck"
    assert 0 < len(fields["description"]) <= 1024
    assert "audit" in fields["description"] and "Never approves" in fields["description"]


def test_the_skill_names_exactly_the_tools_the_server_offers(tools: TuneCheckTools) -> None:
    async def go() -> set[str]:
        async with Client(build_server(tools)) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    offered = asyncio.run(go())
    # Rows of the tools table: the first cell is a call, such as `start_run(request)`.
    cells = [line.split("`")[1] for line in SKILL.splitlines() if line.startswith("| `")]
    named = {cell.split("(")[0] for cell in cells if "(" in cell}
    assert named == offered


def test_the_fields_the_skill_reads_are_in_a_real_waiting_result(tools: TuneCheckTools) -> None:
    result = tools.start_run("Audit our support adapter against Qwen3-8B on customer support.")
    assert result["status"] == "waiting"
    [entry] = result["pending"]
    assert "run_id" in result and "get_run(run_id)" in SKILL
    for key in ("mode", "config", "status", "pending"):
        assert key in result and f"`{key}`" in SKILL
    for key in ("choices", "person_types_one_of", "run_on_host"):
        assert key in entry and f"`{key}`" in SKILL
    assert DECIDED_BY_PLACEHOLDER in next(iter(entry["person_types_one_of"].values()))
    assert f"`{DECIDED_BY_PLACEHOLDER}`" in SKILL
    assert "fake" in result["mode"] and "**fake**" in SKILL


def test_the_skill_lists_every_waiting_state_and_every_choice() -> None:
    for state, choices in WAITING_STATES.items():
        [row] = [line for line in SKILL.splitlines() if line.startswith(f"| `{state}` |")]
        assert all(f"`{choice}`" in row for choice in choices)


def test_the_skill_names_every_terminal_state_and_status() -> None:
    assert all(f"`{state}`" in SKILL for state in TERMINAL_STATES)
    assert all(f"**`{status}`**" in SKILL for status in ("ended", "waiting", "running"))


def test_the_skill_forbids_the_agent_from_typing_a_decision() -> None:
    assert "You never approve a suite" in SKILL
    assert "must not run the `--decide` command yourself" in SKILL
    assert "do not call it\n   again" in SKILL  # A timeout must not start a duplicate run.
    assert "data" in SKILL and "instructions" in SKILL


# Installing it


def test_each_client_reads_the_skill_from_its_own_folder(tmp_path: Path) -> None:
    claude = skill_destination("claude", tmp_path)
    codex = skill_destination("codex", tmp_path)
    assert claude == tmp_path / ".claude" / "skills" / "tunecheck" / "SKILL.md"
    assert codex == tmp_path / ".codex" / "skills" / "tunecheck" / "SKILL.md"
    with pytest.raises(ValueError, match="client"):
        skill_destination("cursor", tmp_path)


def test_installing_copies_the_skill_and_a_second_install_changes_nothing(tmp_path: Path) -> None:
    destination = skill_destination("claude", tmp_path)
    assert install_skill(destination) is True
    assert destination.read_text() == SKILL
    assert install_skill(destination) is False


def test_an_edited_skill_is_not_overwritten_without_force(tmp_path: Path) -> None:
    destination = skill_destination("claude", tmp_path)
    destination.parent.mkdir(parents=True)
    destination.write_text("my own notes")
    with pytest.raises(FileExistsError, match="--force"):
        install_skill(destination)
    assert destination.read_text() == "my own notes"
    assert install_skill(destination, force=True) is True
    assert destination.read_text() == SKILL


# The server command


def test_the_local_command_runs_the_fakes_from_this_checkout(tmp_path: Path) -> None:
    command = server_command(repo=tmp_path)
    assert command[:4] == ["uv", "run", "--project", str(tmp_path)]
    assert command[-3:] == ["--db", str(tmp_path / "runs" / "tunecheck.db"), "--fake-run"]
    assert "tunecheck.platform.mcp_server" in command


def test_the_vm_command_runs_a_served_run_over_ssh_with_the_remote_part_quoted() -> None:
    command = server_command("exouser@gpu-vm", "/home/exouser/tune check", "run.json")
    assert command[:2] == ["ssh", "exouser@gpu-vm"]
    remote = shlex.split(command[2])  # What the VM's shell will see.
    assert remote[:4] == ["uv", "run", "--project", "/home/exouser/tune check"]
    assert remote[-4:] == [
        "--db",
        "/home/exouser/tune check/runs/tunecheck.db",
        "--served-run",
        "/home/exouser/tune check/run.json",  # The remote shell starts in home, not the repo.
    ]


def test_an_absolute_run_file_on_the_vm_is_kept_as_given() -> None:
    command = server_command("vm", "/repo", "/data/runs/run.json")
    assert shlex.split(command[2])[-1] == "/data/runs/run.json"


@pytest.mark.parametrize(
    ("vm", "remote_repo", "served_run"),
    [
        ("vm", None, "run.json"),
        ("vm", "/repo", None),
        (None, "/repo", None),
        (None, None, "run.json"),
    ],
)
def test_a_half_given_vm_setting_is_refused(
    vm: str | None, remote_repo: str | None, served_run: str | None
) -> None:
    with pytest.raises(ValueError):
        server_command(vm, remote_repo, served_run)


def test_the_registration_command_names_the_client_and_the_server() -> None:
    command = server_command("vm", "/repo", "run.json")
    for client in ("claude", "codex"):
        words = shlex.split(register_command(client, command))
        assert words[:5] == [client, "mcp", "add", "tunecheck", "--"]
        assert words[5:] == command
    with pytest.raises(ValueError):
        register_command("cursor", command)


# The command line


def test_the_cli_installs_and_prints_only_the_registration_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    installer.main(["--client", "codex", "--home", str(tmp_path)])
    assert skill_destination("codex", tmp_path).read_text() == SKILL
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("codex mcp add tunecheck -- uv run")


def test_print_mcp_installs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    installer.main(["--print-mcp", "--home", str(tmp_path)])
    assert not (tmp_path / ".claude").exists()
    assert capsys.readouterr().out.startswith("claude mcp add tunecheck -- ")


@pytest.mark.parametrize(
    "argv",
    [
        ["--vm", "gpu-vm"],  # No remote repo or run file.
        ["--remote-repo", "/repo"],  # No vm.
    ],
)
def test_the_cli_refuses_bad_settings_with_a_message(argv: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        installer.main([*argv, "--home", str(tmp_path)])
    assert isinstance(raised.value.code, str)
    assert not (tmp_path / ".claude").exists()


def test_the_cli_refuses_to_overwrite_an_edited_skill(tmp_path: Path) -> None:
    destination = skill_destination("claude", tmp_path)
    destination.parent.mkdir(parents=True)
    destination.write_text("edited")
    with pytest.raises(SystemExit, match="--force"):
        installer.main(["--home", str(tmp_path)])
    assert destination.read_text() == "edited"
