# The TuneCheck skill

`tunecheck/SKILL.md` teaches Claude Code or Codex to run TuneCheck through its five MCP
tools (decision records 0004 and 0006). The coding agent starts and follows runs and reads
reports. It never approves or decides anything: when a run waits for a person, it shows the
command to type, and the person types it in their own terminal.

## Set it up

From the TuneCheck checkout:

```bash
# 1. Copy the skill where your client looks for it (~/.claude/skills or ~/.codex/skills).
#    It prints the command for step 2.
uv run python -m tunecheck.platform.install_skill --client claude   # or --client codex

# 2. Run the printed command once. On a laptop it registers the server on the fakes:
#    no GPU, and nothing a fake run makes is a result.
claude mcp add tunecheck -- uv run --project <repo> python -m tunecheck.platform.mcp_server \
    --db <repo>/runs/tunecheck.db --fake-run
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

Then ask your coding agent something like "audit the support adapter with TuneCheck".
When the run waits for approval, it shows commands such as:

```bash
uv run --project <repo> python -m tunecheck.main --db <repo>/runs/tunecheck.db --fake-run \
    ... --decide <run_id> approve --decided-by 'YOUR NAME'
```

Type one yourself, with your name, on the machine the result names (`ssh -t <gpu-vm>` for a
VM run).

## Updating it

Edit `tunecheck/SKILL.md` here, then install again. The installer refuses to replace a copy
you changed locally unless you pass `--force`. `tests/platform/test_install_skill.py` checks
that the skill names exactly the tools the server offers, the fields its results carry, and
every choice a person can make, so a change to the server that the skill does not follow
fails the tests.
