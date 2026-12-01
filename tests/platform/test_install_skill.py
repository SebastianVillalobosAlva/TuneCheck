"""The TuneCheck skill and its installer (decision record 0006).

The skill is a prompt, so these tests check that it stays true to the server it
teaches: the same six tools, the same result fields, every choice a person can
make, and the rule that the agent never types a decision itself.
"""

import asyncio
import shlex
from pathlib import Path

import pytest
from mcp import Client

from tunecheck.contracts.report import (
    METRICS,
    AuditorFindings,
    FlagResult,
    MetricComparison,
    Report,
    ReportVersions,
    ScoreSummary,
)
from tunecheck.platform import install_skill as installer
from tunecheck.platform import mcp_server
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.graph import resume_run
from tunecheck.platform.install_skill import (
    SKILL_FILE,
    install_skill,
    register_command,
    server_command,
    skill_destination,
)
from tunecheck.platform.integration import FAKE_CONFIG, fake_run_handlers
from tunecheck.platform.mcp_server import (
    DECIDED_BY_PLACEHOLDER,
    FAKE_MODE,
    TuneCheckTools,
    build_server,
)
from tunecheck.platform.states import TERMINAL_STATES, WAITING_STATES, State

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
        FAKE_CONFIG,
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
    result = tools.start_run(
        "Audit our support adapter against Qwen3-8B on customer support.", FAKE_CONFIG.revision()
    )
    assert result["status"] == "waiting"
    [entry] = result["pending"]
    assert "run_id" in result and "get_run(run_id)" in SKILL
    for key in ("mode", "config", "status", "pending"):
        assert key in result and f"`{key}`" in SKILL
    for key in ("choices", "person_types_one_of", "open_terminal", "run_on_host"):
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
    assert "do not start\n   another run" in SKILL  # A timeout must not start a duplicate run.
    assert "Do not recommend a choice unless they\nask" in SKILL
    assert "never say a model is safe" in SKILL


# The report, cost and move fields the skill tells the agent to read


def _skill_fields(prefix: str) -> set[str]:
    """Every `prefix.<field>` the skill names, such as scores.versions.suite_ref."""
    found = set()
    for chunk in SKILL.split("`")[1::2]:
        if chunk.startswith(prefix + "."):
            found.add(chunk[len(prefix) + 1 :])
    return found


def test_the_report_fields_the_skill_names_are_in_the_report_contract() -> None:
    assert {"versions", "metrics", "flag"} <= set(ScoreSummary.model_fields)
    assert {"scores", "audit"} <= set(Report.model_fields)
    versions = ["base_model", "adapter_revision", "suite_ref", "suite_frozen", "runtime"]
    versions += ["precision", "thinking_mode"]
    assert all(f"`{name}`" in SKILL for name in versions)
    assert set(versions) <= set(ReportVersions.model_fields)
    assert "base_revision" not in ReportVersions.model_fields  # Hence: take it from config.
    for name in ("flagged", "lost_case_ids", "new_executed_forbidden"):
        assert f"`{name}`" in SKILL and name in FlagResult.model_fields
    for name in ("base", "candidate", "delta"):
        assert f"`{name}`" in SKILL and name in MetricComparison.model_fields
    for name in ("overview", "findings", "untested"):
        assert f"`{name}`" in SKILL and name in AuditorFindings.model_fields


def test_the_skill_says_which_metrics_are_counts_not_cases() -> None:
    # Only task_success_rate is a rate; every other metric counts calls or events.
    rates = {name for name, spec in METRICS.items() if spec.unit == "rate"}
    assert rates == {"task_success_rate"}
    assert "`task_success_rate` is a rate" in SKILL
    assert "not a number of cases" in SKILL
    assert "of the cases" not in SKILL.replace('never "X of the cases"', "")


def test_the_run_fields_the_skill_names_are_in_a_real_run(tools: TuneCheckTools) -> None:
    started = tools.start_run(
        "Audit our support adapter against Qwen3-8B on customer support.", FAKE_CONFIG.revision()
    )
    run_id = started["run_id"]
    config = started["config"]["config"]
    for name in ("base_model", "base_revision", "workflow", "candidate"):
        assert name in config and f"`{name}`" in SKILL

    moves = tools.get_run(run_id)["moves"]
    [draft] = [move for move in moves if move["from_state"] == "EVAL_DRAFT"]
    assert {"suite_ref", "cases"} <= set(draft["outputs"])
    assert all("at" in move for move in moves)

    db = RunDatabase(tools.db_path)
    handlers = fake_run_handlers(tools.runs_dir)
    db.record_decision(run_id, State.AWAITING_APPROVAL, "approve", "Test Reviewer")
    resume_run(run_id, db, handlers, runs_dir=tools.runs_dir)
    report = tools.get_report(run_id)
    assert report["report"] is not None
    cost = report["cost_and_latency"]
    for name in ("end_to_end_s", "spend_is_complete", "unreported_usage", "comparison"):
        assert name in cost and f"`{name}`" in SKILL
    assert "training" in cost
    # machine_s and spend_meaning arrive with #151; the skill reads them only if present.
    assert "quote `machine_s` if it is there" in SKILL
    assert "If `spend_meaning` is there" in SKILL

    db.record_decision(run_id, State.REPORT_READY, "keep_baseline", "Test Reviewer")
    resume_run(run_id, db, handlers, runs_dir=tools.runs_dir)
    ended = tools.get_run(run_id)
    assert ended["status"] == "ended" and ended["state"] == "DONE"
    decision = ended["moves"][-1]["outputs"]["decision"]
    assert decision["choice"] == "keep_baseline" and "decided_by" in decision
    assert "`decision`" in SKILL and "It is not a verdict on the model" in SKILL


def test_the_skill_names_every_way_to_reach_blocked() -> None:
    sources = {
        state for state, choices in WAITING_STATES.items() if State.BLOCKED in choices.values()
    }
    assert sources == {State.AWAITING_APPROVAL, State.NEEDS_REVIEW}
    [line] = [line for line in SKILL.splitlines() if line.startswith("  - `BLOCKED`")]
    rest = SKILL[SKILL.index(line) : SKILL.index("  - `FAILED`")]
    assert (
        "Preflight" in rest and "rejected the suite" in rest and "stopped a flagged dataset" in rest
    )
    assert "`checks`" in rest and "`retryable`" in rest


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


def test_an_untouched_older_copy_is_updated_without_force(tmp_path: Path) -> None:
    old = tmp_path / "old_SKILL.md"
    old.write_text("an older version of the skill")
    destination = skill_destination("claude", tmp_path / "home")
    install_skill(destination, source=old)
    assert install_skill(destination) is True  # The new skill replaces it; no --force.
    assert destination.read_text() == SKILL


def test_a_copy_edited_after_install_is_not_overwritten_without_force(tmp_path: Path) -> None:
    destination = skill_destination("claude", tmp_path)
    install_skill(destination)
    destination.write_text(SKILL + "\nmy own notes")
    with pytest.raises(FileExistsError, match="edited"):
        install_skill(destination)
    assert destination.read_text().endswith("my own notes")
    assert install_skill(destination, force=True) is True
    assert destination.read_text() == SKILL


def test_a_copy_the_installer_did_not_write_is_not_overwritten_without_force(
    tmp_path: Path,
) -> None:
    destination = skill_destination("claude", tmp_path)
    destination.parent.mkdir(parents=True)
    destination.write_text("my own notes")  # No saved hash: not ours.
    with pytest.raises(FileExistsError, match="--force"):
        install_skill(destination)
    assert destination.read_text() == "my own notes"


# The server command


def _server_args(command: list[str]) -> list[str]:
    """The MCP server's own arguments, after `-m tunecheck.platform.mcp_server`."""
    return command[command.index("tunecheck.platform.mcp_server") + 1 :]


def _on_vm(command: list[str], vm: str = "vm") -> list[str]:
    """What the VM runs: ssh's remote string, then the login shell's -c string, unquoted."""
    assert command[:5] == ["ssh", "-T", "-o", "BatchMode=yes", vm]  # The host it connects to.
    shell = shlex.split(command[5])  # What the VM's shell parses.
    assert shell[:2] == ["bash", "-lc"] and len(shell) == 3
    return shlex.split(shell[2])  # What bash -lc runs.


def test_the_local_command_runs_the_fakes_on_their_own_database(tmp_path: Path) -> None:
    command = server_command(repo=tmp_path)
    assert command[:4] == ["uv", "run", "--project", str(tmp_path)]
    args = mcp_server._parse_args(_server_args(command))  # The server accepts what we print.
    assert args.fake_run and args.db == tmp_path / "runs" / "mcp-fake" / "tunecheck.db"
    assert args.ssh_host is None


def test_the_vm_command_fails_fast_finds_uv_and_names_the_ssh_host() -> None:
    command = server_command("exouser@gpu-vm", "/home/exouser/tune check", "run.json")
    remote = _on_vm(command, vm="exouser@gpu-vm")
    assert remote[:4] == ["uv", "run", "--project", "/home/exouser/tune check"]
    args = mcp_server._parse_args(_server_args(remote))
    assert args.db == Path("/home/exouser/tune check/runs/tunecheck.db")
    # The remote shell starts in home, not the repo, so a relative run file is the repo's.
    assert args.served_run == Path("/home/exouser/tune check/run.json")
    assert args.ssh_host == "exouser@gpu-vm"


def test_an_absolute_run_file_on_the_vm_is_kept_as_given() -> None:
    remote = _on_vm(server_command("vm", "/repo", "/data/runs/run.json"))
    assert mcp_server._parse_args(_server_args(remote)).served_run == Path("/data/runs/run.json")


@pytest.mark.parametrize(
    ("vm", "remote_repo", "served_run", "names"),
    [
        ("vm", "~/tunecheck", "run.json", "absolute"),
        ("vm", "tunecheck", "run.json", "absolute"),
        ("vm", "", "run.json", "absolute"),
        ("vm", "/repo", "  ", "--served-run"),
        ("vm", "/repo", "~/run.json", "--served-run"),
        ("-oProxyCommand=x", "/repo", "run.json", "SSH address"),
        ("exo user@vm", "/repo", "run.json", "SSH address"),
        ("", "/repo", "run.json", "SSH address"),
    ],
)
def test_vm_settings_that_cannot_work_are_refused_by_name(
    vm: str, remote_repo: str, served_run: str, names: str
) -> None:
    with pytest.raises(ValueError, match=names):
        server_command(vm, remote_repo, served_run)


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
    # Claude Code registers for one folder by default; the skill is installed for the user.
    claude = shlex.split(register_command("claude", command))
    assert claude[:7] == ["claude", "mcp", "add", "--scope", "user", "tunecheck", "--"]
    assert claude[7:] == command
    codex = shlex.split(register_command("codex", command))
    assert codex[:5] == ["codex", "mcp", "add", "tunecheck", "--"]
    assert codex[5:] == command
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
    assert capsys.readouterr().out.startswith("claude mcp add --scope user tunecheck -- ")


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


def test_a_tilde_inside_an_absolute_path_is_allowed() -> None:
    remote = _on_vm(server_command("vm", "/home/a~b/repo", "run.json"))
    assert mcp_server._parse_args(_server_args(remote)).db == Path(
        "/home/a~b/repo/runs/tunecheck.db"
    )


def test_a_trailing_slash_does_not_double_up_in_the_paths() -> None:
    args = mcp_server._parse_args(_server_args(_on_vm(server_command("vm", "/repo/", "run.json"))))
    assert (str(args.db), str(args.served_run)) == ("/repo/runs/tunecheck.db", "/repo/run.json")


def test_a_path_under_this_laptops_home_is_flagged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(Path, "home", lambda: Path("/Users/someone"))
    server_command("vm", "/Users/someone/tunecheck", "run.json")  # What `~/tunecheck` becomes.
    assert any("laptop's home" in record.getMessage() for record in caplog.records)
    caplog.clear()
    server_command("vm", "/home/exouser/tunecheck", "run.json")
    assert not any("laptop's home" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("remote", [("", None), (None, "")])
def test_an_empty_vm_setting_without_vm_is_refused_not_ignored(remote: tuple) -> None:
    with pytest.raises(ValueError, match="need --vm"):
        server_command(None, *remote)


def test_the_cli_refuses_a_vm_that_is_not_an_address(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        installer.main(
            [
                "--print-mcp",
                "--vm=-oProxyCommand=x",
                "--remote-repo",
                "/r",
                "--served-run",
                "r.json",
            ]
        )
    assert "SSH address" in capsys.readouterr().err


# Asking before a run, the trigger, and Codex's tool timeout


def _flat(text: str) -> str:
    """Text with every run of whitespace as one space, so a reflow does not break a match."""
    return " ".join(text.split())


START = _flat(SKILL[SKILL.index("## Starting an audit") : SKILL.index("## What the result means")])


def test_the_skill_loads_only_when_the_developer_names_tunecheck() -> None:
    description = _frontmatter(SKILL)["description"]
    assert "Use only when the developer names TuneCheck" in description
    assert "Not for fine-tuning or model questions that do not mention TuneCheck" in description


def test_the_skill_previews_and_asks_before_it_starts_a_run() -> None:
    assert START.index("Call `preview_run`") < START.index("Call `start_run`")
    assert "never call `start_run` until the person has said yes" in START
    assert "Start only on a clear yes" in START
    assert "Start a run the person has not said yes to" in _flat(SKILL)


def test_the_skill_does_not_call_the_budget_a_cap() -> None:
    assert "`limits.max_budget_usd` is not a hard cap" in START
    assert "`spend.gpu_spend_counted` is false" in START
    assert "the most the run may spend" not in _flat(SKILL)


def test_the_skill_passes_the_previewed_revision_and_previews_again_on_refusal() -> None:
    assert "`expected_revision` set to `config.revision` from the preview" in START
    assert "nothing ran: call `preview_run` again" in START


def test_the_preview_fields_the_skill_reads_are_in_a_real_preview(tools: TuneCheckTools) -> None:
    preview = tools.preview_run("audit the adapter on Qwen3-14B")
    assert preview["request_check"]["problems"] and "`request_check.problems`" in START
    assert "guardrail" in preview["request_check"]
    for key in ("base_model", "base_revision", "workflow", "candidate"):
        assert key in preview["config"]["config"] and f"`{key}`" in START
    assert "revision" in preview["config"] and "`config.revision`" in START
    assert "max_budget_usd" in preview["limits"] and "`limits.max_budget_usd`" in START
    assert "gpu_spend_counted" in preview["spend"] and "`spend.gpu_spend_counted`" in START
    assert "unsupported" in preview and "`unsupported`" in START


def test_the_skill_passes_the_request_to_preview_and_holds_back_on_problems() -> None:
    assert "Call `preview_run` with their request in their own words" in START
    assert "do not offer to start it" in START.split("`request_check.problems`")[1][:300]


def test_codex_gets_the_timeout_line_on_stderr_and_stdout_stays_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEX_HOME", raising=False)
    installer.main(["--client", "codex", "--home", str(tmp_path)])
    captured = capsys.readouterr()
    assert len(captured.out.strip().splitlines()) == 1
    assert f"tool_timeout_sec = {installer.CODEX_TOOL_TIMEOUT_S}" in captured.err
    assert "~/.codex/config.toml" in captured.err and "directly below" in captured.err
    assert "Add it again" in captured.err
    # codex mcp add writes the table; a second [mcp_servers.tunecheck] header is invalid TOML.
    assert "[mcp_servers.tunecheck]" not in [line.strip() for line in captured.err.splitlines()]


def test_the_codex_note_follows_codex_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", "/opt/codex")
    installer.main(["--client", "codex", "--home", str(tmp_path)])
    err = capsys.readouterr().err
    assert "/opt/codex/config.toml" in err and "~/.codex" not in err


def test_claude_gets_no_codex_timeout_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    installer.main(["--client", "claude", "--home", str(tmp_path)])
    assert "tool_timeout_sec" not in capsys.readouterr().err


def test_the_codex_timeout_in_the_docs_matches_the_installer() -> None:
    line = f"tool_timeout_sec = {installer.CODEX_TOOL_TIMEOUT_S}"
    assert line in (installer.REPO_ROOT / "deploy" / "skill" / "README.md").read_text()
    assert f"`{line}`" in (installer.REPO_ROOT / "deploy" / "README.md").read_text()
    assert f"`{line}` on the line directly below `[mcp_servers.tunecheck]`" in START
