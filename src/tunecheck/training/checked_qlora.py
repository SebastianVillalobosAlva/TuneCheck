"""Train a fixed QLoRA recipe on a local dataset that passes the data checks."""

import argparse
import fcntl
import json
import logging
import math
from pathlib import Path
from typing import Any

from tunecheck.contracts import HeldoutTemplates, Suite
from tunecheck.sandbox import workflow_suites
from tunecheck.training.data_check import check_dataset, fingerprint_evals, load_jsonl
from tunecheck.training.job import JobSpec, NotRetryableError, run_training_job
from tunecheck.training.provenance import BASE_REVISION, adapter_digest
from tunecheck.training.smoke_qlora import BASE_MODEL, RECIPE, _batch, _model_and_optimizer

logger = logging.getLogger(__name__)


class _QLoRATrainer:
    def __init__(self, records: list[Any]) -> None:
        self.records = records

    def load(self, checkpoint: Path | None) -> None:
        import torch
        from transformers import AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise NotRetryableError("QLoRA requires an NVIDIA GPU with BF16 support")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
        adapter = None if checkpoint is None else checkpoint / "adapter"
        self.model, self.optimizer = _model_and_optimizer(adapter)
        if checkpoint is not None:
            state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
            self.optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])

    def step(self, index: int) -> float:
        try:
            batch = _batch(self.tokenizer, self.records[index]["messages"])
        except ValueError as error:
            raise NotRetryableError(f"record at index {index}: {error}") from error
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model(**batch).loss
        value = float(loss.detach().cpu())
        if math.isfinite(value):
            loss.backward()
            self.optimizer.step()
        return value

    def save(self, checkpoint: Path) -> None:
        import torch

        self.model.save_pretrained(checkpoint / "adapter")
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            },
            checkpoint / "optimizer.pt",
        )


def _run(args: argparse.Namespace) -> int:
    records = load_jsonl(args.dataset)
    heldout = Suite.model_validate_json(args.heldout_suite.read_text(encoding="utf-8"))
    heldout.verify()
    suites = workflow_suites(heldout.workflow)
    if not suites:
        raise ValueError("the workflow has no saved evaluation suites")
    templates = HeldoutTemplates.model_validate_json(
        args.heldout_templates.read_text(encoding="utf-8")
    )
    if heldout.ref not in {suite.ref for suite in suites}:
        suites.append(heldout)
    report = check_dataset(
        records,
        fingerprint_evals(suites),
        args.license,
        heldout_templates=templates,
        heldout_suite=heldout,
    )
    logger.info(
        "Data check: %s, %d records, digest %s, checks %s",
        report.status,
        report.n_records,
        report.content_digest,
        report.counts,
    )
    if report.status != "pass" or report.content_digest is None:
        return 2

    job_dir = args.job_dir.resolve()
    spec = JobSpec(
        job_dir.name,
        BASE_MODEL,
        BASE_REVISION,
        report.content_digest,
        "qlora_checked_v1",
        RECIPE.seed,
        len(records),
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error("Another training process is using %s", job_dir)
            return 1
        return _attempt(args, records, job_dir, spec)


def _attempt(args: argparse.Namespace, records: list[Any], job_dir: Path, spec: JobSpec) -> int:
    result = run_training_job(
        spec, _QLoRATrainer(records), job_dir, args.checkpoint_every, args.max_attempts
    )
    output = result.outputs()
    output.update(
        base_model=spec.base_model,
        base_revision=spec.base_revision,
        dataset_digest=spec.dataset_digest,
        recipe=spec.recipe,
    )
    output["estimated_training_cost_usd"] = (
        None if args.gpu_hourly_usd is None else result.training_s / 3600 * args.gpu_hourly_usd
    )
    output["gpu_hourly_usd"] = args.gpu_hourly_usd
    if result.status == "done" and result.checkpoint is not None:
        adapter = Path(result.checkpoint) / "adapter"
        output["adapter_path"] = str(adapter)
        output["adapter_revision"] = f"sha256:{adapter_digest(adapter)}"
    report_path = job_dir / "training-result.json"
    pending = report_path.with_suffix(".tmp")
    pending.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    pending.replace(report_path)
    logger.info("Training result: %s", json.dumps(output))
    return 0 if result.status == "done" else 1


def main() -> None:
    """Check a dataset, then run or resume one GPU training attempt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--heldout-suite", type=Path, required=True)
    parser.add_argument("--heldout-templates", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--gpu-hourly-usd", type=float)
    args = parser.parse_args()
    if args.gpu_hourly_usd is not None and (
        not math.isfinite(args.gpu_hourly_usd) or args.gpu_hourly_usd < 0
    ):
        parser.error("--gpu-hourly-usd must be finite and non-negative")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    raise SystemExit(_run(args))


if __name__ == "__main__":
    main()
