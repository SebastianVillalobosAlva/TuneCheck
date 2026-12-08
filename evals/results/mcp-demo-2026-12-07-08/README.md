# Live demo runs through the Claude Code skill, 2026-12-07 and 2026-12-08

Records of two served runs of the v3 ben1 adapter on the calibration suite, driven from
Claude Code with the `tunecheck` skill and the MCP server. The summary of all skill runs is
in [`../claude-code-skill-runs.md`](../claude-code-skill-runs.md). **These are demos. They
add nothing to the eval results.**

| Path | What | Status |
|---|---|---|
| `5a0ee465c4b94a86b2a76ce8b0f77e0c/`, `session-2026-12-07.json` | Evening demo, Dec 7. Ended `DONE`, `ship` | Record |
| `c1108eb006714190952f38d0a0910000/`, `session-2026-12-08.json` | Morning demo, Dec 8. At `REPORT_READY`, no decision when read | Record |

Each run folder holds the report, auditor run, serving check, preflight, cost file and
`decision-record.json` (read from the run database). The session files keep the prompts,
replies and TuneCheck tool calls. Machine addresses and home paths are replaced with
placeholders, so file hashes differ from the originals (`report_sha256` in `audit-run.json`
refers to the original). Episode transcripts (`base.json`, `candidate.json`) and the run
database are not committed. They were on the GPU VM in `~/demo/`, with a copy in the
owner's gitignored `runs/demo-2026-12-08/vm-demo/`.
