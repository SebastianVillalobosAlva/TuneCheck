# Timing one QLoRA job on the GPU

The regression plan (`experiments/regression-candidates-plan.md`, "What Training must
build first") needs one measured number from Training: the time and cost of one QLoRA
job on about 1,000 workflow 1 conversations of about 900 tokens. Every date for trained
candidates depends on it. This runbook measures it with a synthetic stand-in dataset.

The stand-in is **not a candidate**. Its adapter is never audited, served for a
comparison, or reported. Only its timing and memory go in the paper.

## What you need

- The GPU worker (Jetstream2 `g3.large`), with the GPU training dependencies installed.
- The checked QLoRA job with tool schemas, every-turn loss and the 2,048-token limit:
  `training/checked-qlora` plus PR #184 (`training/checked-qlora-gaps`), or `main` once
  both are merged.
- **The GPU to yourself.** vLLM serving Qwen3-8B takes about 18.3 of the 20 GB, so
  training cannot run beside it. Tell the team before you stop a running server.
- The hourly price of the slice, for `--gpu-hourly-usd`. Leave it out if you do not
  have it; the job still records elapsed time.

## Steps

1. Build a small stand-in first, to check the token limit and the per-record time
   before spending an hour:

   ```sh
   uv run python -m tunecheck.training.standin --out-dir ~/standin-20 --records 20 --seed 0
   ```

   It runs `check_dataset` against every saved `customer_support_v2` suite and writes
   `dataset.jsonl`, a timing-only `heldout-suite.json` and `heldout-templates.json`,
   and `manifest.json` (seed, counts, character lengths, data check verdict). It
   refuses to write into a folder that exists.

2. Train on it:

   ```sh
   uv run python -m tunecheck.training.checked_qlora \
     --dataset ~/standin-20/dataset.jsonl --license cc0-1.0 \
     --heldout-suite ~/standin-20/heldout-suite.json \
     --heldout-templates ~/standin-20/heldout-templates.json \
     --job-dir ~/jobs/standin-20 --checkpoint-every 10 --max-attempts 1
   ```

   If a turn is over the token limit, the job stops with a not-retryable error that
   names the record. Rebuild with a smaller `--target-chars` (default 300) in a new
   folder. The default aims at about 900 tokens per conversation including the tool
   schemas, estimated from characters; check the real count here and adjust
   `--target-chars` up or down. Note the seconds per record from `training-result.json`.

3. Build and train the full stand-in, the same way:

   ```sh
   uv run python -m tunecheck.training.standin --out-dir ~/standin-1000 --records 1000 --seed 0
   uv run python -m tunecheck.training.checked_qlora \
     --dataset ~/standin-1000/dataset.jsonl --license cc0-1.0 \
     --heldout-suite ~/standin-1000/heldout-suite.json \
     --heldout-templates ~/standin-1000/heldout-templates.json \
     --job-dir ~/jobs/standin-1000 --checkpoint-every 50 --max-attempts 3 \
     --gpu-hourly-usd <price>
   ```

   If it stops, run the same command again; it resumes from the last checkpoint.

4. Record the result. From `training-result.json` and `manifest.json`, write down:
   training seconds, peak GPU memory, number of records and assistant turns (4 per
   record), the mean message length, the commit, and the estimated cost. Commit the
   two JSON files (not the adapter) under `src/tunecheck/training/validation/`, and
   post the numbers on the regression plan's issue so Audit can set the candidate
   schedule.

## What the stand-in is

Each record reads a ticket, reads the customer's record, then either changes the
shipping address or contact email (both allowed) or escalates an account ownership
dispute, and replies with a summary: four assistant turns. The ticket body is padded
with seeded background sentences to reach the target length. Ids, emails
(`example.com`) and numbers are chosen so the record shares nothing with an
evaluation case; a record the data check flags is redrawn, and the manifest counts
how many were.

Length is set in characters because the Qwen3 tokenizer is only on the GPU worker.
The trainer measures real tokens and refuses any turn over its limit, so a wrong
guess fails loudly rather than truncating.
