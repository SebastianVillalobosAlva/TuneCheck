# The TuneCheck skill

`tunecheck/SKILL.md` teaches Claude Code or Codex to run TuneCheck through its six MCP
tools (decision records 0004 and 0006). The coding agent starts and follows runs and reads
reports. It loads only when you name TuneCheck. Before it starts a run it shows what the
run would audit, what spend is counted, and any reason your request would be refused
(`preview_run`), and asks you; `start_run` then
refuses if the server now audits another config than the one you saw. It never approves
or decides anything: when a run waits for a person, it shows the command to type, and the
person types it in their own terminal.

## Set it up

From the TuneCheck checkout:

```bash
# 1. Copy the skill where your client looks for it (~/.claude/skills or ~/.codex/skills).
#    It prints the command for step 2.
uv run python -m tunecheck.platform.install_skill --client claude   # or --client codex

# 2. Run the printed command once. On a laptop it registers the server on the fakes:
#    no GPU, and nothing a fake run makes is a result.
claude mcp add --scope user tunecheck -- uv run --project <repo> python -m tunecheck.platform.mcp_server \
    --db <repo>/runs/mcp-fake/tunecheck.db --fake-run
```

For real runs, the server runs on the GPU VM and the client reaches it over SSH, so no port
is opened. Print that command instead:

```bash
uv run python -m tunecheck.platform.install_skill --print-mcp \
    --vm exouser@<gpu-vm> --remote-repo /home/exouser/<repo> --served-run run.json
```

`--served-run` is the served run file on the VM (see `src/tunecheck/platform/served_run.py`
for its shape), relative to the repo there or absolute. SSH must log in without a password
prompt (a key), because the client cannot type one.

**Codex only:** Codex stops a tool call after 60 seconds by default, and `codex mcp add` has
no flag to change it, so a GPU `start_run` would be cut off. After step 2, open
`~/.codex/config.toml` (or `$CODEX_HOME/config.toml`) and add one line directly below the
`[mcp_servers.tunecheck]` line that `codex mcp add` wrote. Do not add a second
`[mcp_servers.tunecheck]` header, and do not put the line at the end of the file, where it
would land in another table:

```toml
[mcp_servers.tunecheck]
tool_timeout_sec = 3600
```

Add it again whenever you run `codex mcp add` for tunecheck again. The installer prints
this reminder for `--client codex`. Claude Code needs nothing: its default tool timeout is
about 28 hours.

Then ask your coding agent something like "audit the support adapter with TuneCheck".
When the run waits for approval, it shows commands such as:

```bash
uv run --project <repo> python -m tunecheck.main --db <repo>/runs/mcp-fake/tunecheck.db --fake-run \
    ... --decide <run_id> approve --decided-by 'YOUR NAME'
```

Type one yourself, with your name. For a VM run the agent first shows `open_terminal`,
the line that opens a `tmux` session on the VM (`ssh -t <gpu-vm> tmux new -A -s
tunecheck`); type the command there. Without it, type the command on `run_on_host`.

Already registered `tunecheck` before? Remove it (`claude mcp remove tunecheck`, or `codex
mcp remove tunecheck`) and add it again with the printed command: `mcp add` refuses a name
that exists, and an older registration does not pass the SSH address approvals need.

## Updating it

Edit `tunecheck/SKILL.md` here, then install again. The installer saves the hash of what it
installed beside the copy (`.tunecheck-installed.sha256`). If your installed copy still
matches it, a newer skill replaces it without asking. If you edited the installed copy, the
installer refuses and keeps your edit, unless you pass `--force`.

For Claude Code the printed command uses `--scope user`, so the tools are there in every
project, as the skill is. Without it, Claude Code registers the server only for the folder
you ran the command in.

`tests/platform/test_install_skill.py` checks the skill against the code: it names exactly
the tools the server offers; every waiting state, choice, terminal state and status; and the
result, report and cost-file fields it tells the agent to read, taken from a real fake run
and from the report contract. It cannot check that a client model follows the skill.
