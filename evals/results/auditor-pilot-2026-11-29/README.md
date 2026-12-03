# Auditor pilot, 2026-11-29 (decision record 0009)

`summary.json` is the file the pilot wrote, unchanged
(sha256 `bd1ec963c6efe6460f22b8287028af556b97c03285e17c3005e19150cc1debed`). It counts
whether the agents' model finishes its audits. It does not judge whether the findings
are right, and both comparisons it audits come from scripted fakes, so it is **not an
eval result**.

| Item | Value |
|---|---|
| Code | main `1d4cf1f1260120ee14e725c9b46e3a49f13cb9f0` |
| Agents' model | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16, auditor prompt v9 |
| Server | vLLM 0.32.0 on the agents' instance |
| Time | 2026-11-29, about 16:28 to 16:33 US Eastern |

Command, rebuilt from the settings `summary.json` records and the script's arguments (the
typed line was not saved with the output), with the `TUNECHECK_AUDITOR_*` settings
pointing at the agents' server:

```bash
uv run python -m experiments.auditor_pilot --out <new folder> \
    --runs 5 --pass-at 8 --max-steps 20 --max-tokens 120000
```

Each audit's turns, tokens and refused submissions are under `runs`. All five `regressed`
audits took 9 turns on the same input tokens, and all five `unchanged` audits took 20
turns on the same input tokens. Read the ten as close to two distinct runs, not ten
independent ones.
