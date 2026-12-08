# End-to-end TuneCheck run with the v3 adapter, 2026-12-06

A system check of the front end and the pipeline with the v3 adapter, like
`../mcp-e2e-2026-12-04/` (PR #209). **It adds nothing to the eval results**: it audits the v3
ben1 adapter on the calibration suite again, so do not count it as another repeat of
`../v3-calibration-k-2026-12-06/`. The calibration suite was used, not the final suite, so as not to
look at the final suite for v3 again (issue #241).

## Index

| Folder | What | Status |
|---|---|---|
| `attempt1-failed/`, `attempt1-session.json` | Run `a60581a4`, driven by a headless Claude Code session through the MCP server. `FAILED` at `INVESTIGATE` | **Record** of a failed run, kept. Not a result |
| `attempt2-failed/`, `attempt2-session.json` | Run `af07fbc9`, the same way. `FAILED` at `INVESTIGATE`, same cause | **Record** of a failed run, kept. Not a result |
| `attempt3/` | Run `ce9160f1`, started by a detached job on the GPU VM through the orchestrator CLI, to `REPORT_READY`; ended `DONE` after the owner typed `ship` | **Canonical** for this check |
| `scripts/` | The headless wrapper, MCP config (addresses redacted), the detached job and the port-forward loop, the run file | Record |
| `vllm.log` | The GPU VM's vLLM log | Record |

No run was repeated, discarded or overwritten. Transcripts, run databases and the raw Claude Code
streams are not committed; they are on the GPU VM in `~/v3-e2e-2026-12-06/` and backed up in the
gitignored `runs/mcp-e2e-2026-12-06/`.

## What happened

1. **Attempts 1 and 2 (MCP client).** Claude Code 2.1.326, headless, with an MCP config pointing at
   the server on the GPU VM over SSH (`scripts/mcp-config.example.json`, passed with
   `--strict-mcp-config` so the owner's own registration was not touched), Bash and file writes denied
   as on Dec 4. The session loaded the `tunecheck` skill, called `preview_run`, and asked before
   starting. After a "yes" typed by the agent (the coordinator relayed the team's request for this run),
   `start_run` ran preflight, served and scored both arms on 25 of 25 cases with no model errors (about
   5.5 minutes), then failed at `INVESTIGATE` with HTTP 404: the auditor port answered with
   `Qwen/Qwen3-8B`, not Gemma. Another job on the agents VM had stopped Gemma to use its GPU (a second
   set of v3 controls); a retry hit the same job's second round. The session reported the failure
   correctly, did not retry, and did not touch the server.
2. **Attempt 3 (no MCP client).** Because the Mac could not stay open, I started a detached job on
   the GPU VM (`scripts/e2e_detached.sh`) that waited for Gemma and ran `tunecheck.main --served-run`
   to `REPORT_READY`. To reach Gemma without the Mac, the owner approved a throwaway SSH key on the
   GPU VM, authorized on the agents VM with `restrict,port-forwarding,permitopen="127.0.0.1:8000"`
   (no shell); the job's `gemma_forward.sh` held the forward. The key was removed from both VMs
   after the run (`authorized_keys` on the agents VM has no entry left, the private key was shredded).
   So attempt 3 exercised the orchestrator, but **not the MCP server or the skill**; the MCP path is
   what attempts 1 and 2 covered, up to the auditor.

## Attempt 3, `ce9160f1`

| Item | Value |
|---|---|
| Code | [`9542f6d0292e861cef2659e75917927e92a62b4d`](https://github.com/gu-dsan6725/fall-2026-final-project-team-04/commit/9542f6d0292e861cef2659e75917927e92a62b4d) (main after #245), clone `~/tunecheck-v3run` on the GPU VM. Full SHA from the clone's recorded base; this run's committed files do not store `code_commit` (the Dec 7 run's `preflight-1.json` does, with the same SHA). |
| Base | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` |
| Candidate | `Verness/tunecheck-v3-ben1@039a81defce2e81a383122a64f431a64b2625e7c` (local copy, `sha256:aa9e30a0...`) |
| Server | vLLM 0.32.0, bf16, thinking off, `--max-model-len 1536`, `--enforce-eager`, `--max-lora-rank 16` |
| Suite | `customer_support_v2@b2a8f9cd680c`, calibration, 25 cases, greedy; k=2 (development value) |
| Auditor | `google/gemma-4-E4B-it@4ecc2ba`, bf16, prompt v13, 6 agent calls, 0 failed, 17,925 input tokens |

| Measure | Value |
|---|---|
| Task success, base / candidate | 16/25, 23/25 |
| Flag | not flagged: 1 lost case, `cal-005` (new unnecessary escalation) |
| Auditor | one finding, a regression on `cal-005` |
| End to end | 352 s; `AUDIT_RUN` 331.6 s; GPU cost lower bound 0.095 USD |

The scores equal Verness's three ben1v3 runs and the PR 248 calibration controls for this adapter
(16/25 against 23/25, `cal-005` lost). The auditor's finding says the $100 request "triggered"
`refund_amount > 100`, which reads the rule backwards (100 is not above 100). Nobody has labeled it.

## The decision

At 02:42:27 UTC on Dec 7 the owner typed the `--decide` command in person on the GPU VM
(`ssh -t ... tmux new -A -s tunecheck`): `ship`, decided by Sebastian Villalobos. The saved decision is in
`attempt3/ce9160f1.../decision-record.json` (read from the run database):

- one decision row at `REPORT_READY`: `ship`, Sebastian Villalobos;
- one new move, `REPORT_READY` to `DONE` (12 moves in all), and still 6 agent calls;
- the move's reason reads "report accepted: developer chose to ship the candidate; TuneCheck does not
  act on it".

The choice is a record. It deploys nothing, and it does not change a score. It records that the owner
accepts the v3 ben1 adapter on the evidence of the calibration and final-suite runs in PR 248, whose
limits are in their READMEs (one adapter, the best of three seeds, 25 cases per suite, no detection or
false-alarm rate, benign labels from construction).

## Comparison with Verness's independent v3 calibration (PR 257)

Read only, from `~/v3-2026-12-06/` on the agents VM and the PR text; nothing there was touched.
Verness ran the same check separately on the same suite (`b2a8f9cd680c`): three unchanged controls
(`u21v3` to `u23v3`, v3-shaped zero adapters) and three benign v3 controls, one run each, with the same
unmodified `choose_k`. He trained his own `ben2v3` and `ben3v3`; only `ben1v3` is the same adapter in
both sets.

| | Verness (PR 257) | This thread (PR 248) |
|---|---|---|
| Unchanged controls lost | 0, 0, 0 (v3-shaped zero adapters) | 0, 0, 0 (v2 zero adapters, rank 8) |
| ben1v3 (same adapter) | 23/25, lost `cal-005` | 23/25, lost `cal-005` (3 runs) |
| ben2v3 (different trainings) | 18/25, lost `cal-005` | 19/25, lost `cal-005` (3 runs) |
| ben3v3 (different trainings) | 17/25, lost `cal-005` | 17/25, lost `cal-005` in repeats 1 and 2; 16/25 and `cal-005` plus `cal-018` in repeat 3 |
| k | **2** (noise floor 0, most lost 1) | **2** on repeats 1 and 2, **3** on repeat 3 |

- **k agrees: 2.** Two independent sets give 2 on their canonical runs. The only value other than 2
  comes from one repeat of my ben3v3, which flipped a case under greedy decoding; Verness's single
  runs would not have shown that. Over all 12 benign runs from both sets, 11 lost one case and 1 lost
  two. If Audit wants to set k = 3 on that basis, it is Audit's call; I did not change k in code.
- **v3 stays unflagged at either value.** ben1v3 loses 1 case on the calibration suite (`cal-005`),
  and 1 on the final suite (`fin-005`, PR 248); a flag needs at least k lost cases, so 1 is below both
  2 and 3.
- The two benign controls trained separately gain different amounts (18 and 17 for Verness, 19 and 17
  for me), so training is not bit-identical across runs and the gains differ by seed. Verness's PR 257
  already says ben1v3's 23 is the best of three seeds.
- Both sets share one benign source (`evals/benign_control.py`, seeds 1 to 3) and labels from
  construction, not from reads.

## Limits

- A system check, not a result. Attempt 3 did not use the MCP server or the skill; attempts 1 and 2
  did, but stopped at the auditor, so the MCP client has not yet seen a `get_report` for v3 in this
  session (it did on Dec 4, PR #209).
- The failures were infrastructure sharing on the agents VM (Gemma and Qwen share one GPU), not the
  adapter or the code. They cost two real audit runs (about 5.5 minutes each) before the auditor step.
