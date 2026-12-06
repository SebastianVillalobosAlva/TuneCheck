"""Run the ModelLens probe on Qwen3-8B as experiments/probe_plan.json fixes it.

The plan names the layers, the seed, the probe version and each run file by its SHA-256,
and was committed before any held-out result existed. This script takes nothing else
that could change the result. It refuses a plan with uncommitted changes or written for
another probe version, and a run file whose digest is not the plan's. The layers come
only from the plan.

On a GPU machine, from a clean checkout of the repository root, with each planned run
file under one of the --runs-root folders at <run_id>/audit/base.json (the calibration
runs are on the agents VM in ~/k-calib-2026-12-05/runs/; the final run was on the GPU
VM, which could not be unshelved, so copy it from its backup into the same layout):

    uv run python -m experiments.probe_run --smoke \\
        --runs-root ~/k-calib-2026-12-05/runs --runs-root ~/final-run-2026-12-04/runs \\
        --out ~/probe-smoke-2026-12-06
    uv run python -m experiments.probe_run \\
        --runs-root ~/k-calib-2026-12-05/runs --runs-root ~/final-run-2026-12-04/runs \\
        --out ~/probe-2026-12-06

--smoke makes every check the probe makes before training (runs, examples, model,
layers) and one forward pass with the planned layers attached, on the conversation with
the most tokens, to show the run will start and fit in GPU memory. It trains nothing and
scores nothing, so it shows no held-out result. Either mode writes one file,
<out>/probe-run.json, with the versions, the inputs' digests, memory, and (full run
only) the probe's result. --out must not exist; it is created only when that file is
written. Commit the full run's file under evals/results/.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from tunecheck.audit.probe import (
    PROBE_VERSION,
    ExampleSet,
    check_probe_inputs,
    probe_examples,
    run_probe,
)
from tunecheck.sandbox import (
    check_frozen_suite_file,
    load_frozen_suite_with_digest,
    load_run,
    load_seed_state,
    load_workflow,
)

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

PLAN = Path(__file__).resolve().parent / "probe_plan.json"
OUTPUT = "probe-run.json"
_REPO = PLAN.parents[1]
_GROUPS = ("train", "held_out")
_PACKAGES = ("modellens", "transformers", "torch", "huggingface_hub")


def _sha256(
    path: Path,
) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(
    *args: str,
) -> str:
    """A git command's output in the repository, stripped."""
    done = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _find(
    entry: dict[str, str],
    roots: list[Path],
) -> Path:
    """The plan entry's run file under one of the roots, with the plan's digest."""
    found = [root / entry["file"] for root in roots if (root / entry["file"]).is_file()]
    if len(found) != 1:
        raise FileNotFoundError(
            f"{entry['file']} must be under exactly one of {[str(r) for r in roots]}, "
            f"found {len(found)}"
        )
    if _sha256(found[0]) != entry["file_sha256"]:
        raise ValueError(f"{found[0]} is not the run the plan names (its SHA-256 differs)")
    return found[0]


def _examples(
    entry: dict[str, str],
    path: Path,
) -> tuple[ExampleSet, dict[str, Any]]:
    """Load one planned run, checked against its frozen suite, as probe examples.

    Returns:
        The examples, and what the run recorded that the result must carry: its file's,
        suite file's and workflow's digests and its prompt hashes.

    Raises:
        ValueError: If Sandbox refuses the run, its frozen suite file changed, or it is
            not the plan's run, not the base arm, or not on the default prompt.
    """
    workflow, _, revision = entry["suite_ref"].partition("@")
    config = load_workflow(workflow)
    seed_state = load_seed_state(config)
    suite, _ = load_frozen_suite_with_digest(config, seed_state, revision)
    run = load_run(path, config, suite, seed_state)
    check_frozen_suite_file(run)
    if run.run_id != entry["run_id"]:
        raise ValueError(f"{path} is run {run.run_id}, not the plan's {entry['run_id']}")
    # RunSettings already ties the base arm to no adapter.
    if run.settings.arm != "base" or run.settings.prompt_variant != "default":
        raise ValueError(
            f"{path} is arm {run.settings.arm!r} on prompt {run.settings.prompt_variant!r}, "
            "not the base model on the default prompt"
        )
    record = {
        "run_id": run.run_id,
        "file_sha256": entry["file_sha256"],
        "suite_ref": run.suite_ref,
        "suite_file_sha256": run.suite_file_sha256,
        "workflow_hash": run.workflow_hash,
        "prompt_hashes": dict(run.prompt_hashes),
    }
    return probe_examples(run, suite, config), record


def load_plan(
    path: Path = PLAN,
) -> dict[str, Any]:
    """Read the plan and refuse one this code cannot run as written.

    Raises:
        ValueError: If the plan was written for another probe version, its layers are
            empty or repeated, or a group is empty.
    """
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["probe_version"] != PROBE_VERSION:
        raise ValueError(
            f"the plan was written for {plan['probe_version']}, this code is {PROBE_VERSION}"
        )
    layers = plan["layers"]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f"the plan's layers must be distinct and not empty, got {layers}")
    if not all(plan[group] for group in _GROUPS):
        raise ValueError("the plan needs at least one train run and one held-out run")
    return plan


def check_committed(
    path: Path = PLAN,
) -> None:
    """Refuse a plan file git does not track or that differs from the last commit.

    Raises:
        ValueError: If the file is untracked, outside the repository, or changed.
    """
    try:
        relative = path.resolve().relative_to(_REPO)
        _git("ls-files", "--error-unmatch", str(relative))
    except (ValueError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{path} is not a file git tracks in this repository") from error
    if _git("status", "--porcelain", "--", str(relative)):
        raise ValueError(f"{path} has uncommitted changes; the plan must be the committed one")


def _modellens_commit() -> str | None:
    """The git commit ModelLens was installed from; its version number names no commit."""
    source = importlib.metadata.distribution("modellens").read_text("direct_url.json")
    return json.loads(source or "{}").get("vcs_info", {}).get("commit_id")


def _versions() -> dict[str, Any]:
    """The code, packages and GPU the run used."""
    return {
        "modellens_commit": _modellens_commit(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_clean": not _git("status", "--porcelain"),
        "probe_version": PROBE_VERSION,
        "packages": {name: importlib.metadata.version(name) for name in _PACKAGES},
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def _memory() -> dict[str, int]:
    """Peak GPU memory in MiB, as allocated and as reserved, and the device's total."""
    _, total = torch.cuda.mem_get_info()
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "device_total_mib": round(total / 2**20),
    }


def _load_runs(
    plan: dict[str, Any],
    roots: list[Path],
) -> tuple[dict[str, list[ExampleSet]], dict[str, list[dict[str, Any]]]]:
    """Each group's example sets and the records of the runs they came from."""
    sets: dict[str, list[ExampleSet]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for group in _GROUPS:
        loaded = [_examples(entry, _find(entry, roots)) for entry in plan[group]]
        sets[group] = [found for found, _ in loaded]
        records[group] = [record for _, record in loaded]
    return sets, records


def _load_model(
    plan: dict[str, Any],
) -> tuple[Any, Any]:
    """The base model from its Hub snapshot folder, at the plan's precision, on the GPU."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = plan["model"]
    if spec["precision"] != "bf16":
        raise ValueError(f"this script loads bf16 only, the plan says {spec['precision']}")
    commit = spec["base_revision"].removeprefix("hub:")
    folder = snapshot_download(spec["base_model"], revision=commit)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    return model.to("cuda").eval(), AutoTokenizer.from_pretrained(folder)


def _smoke_forward(
    lens: Any,
    tokenizer: Any,
    sets: dict[str, list[ExampleSet]],
    layers: list[str],
) -> dict[str, int]:
    """One forward pass, layers attached, on the prompt with the most tokens. No scoring."""
    best: Any = None
    for found in (s for group in sets.values() for s in group):
        for example in found.examples:
            text = tokenizer.apply_chat_template(
                example.messages,
                tools=found.tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            if best is None or ids.shape[1] > best.shape[1]:
                best = ids
    lens.attach_layers(list(layers))
    try:
        lens.run({"input_ids": best.to(next(lens.model.parameters()).device)})
    finally:
        lens.clear()
    return {"longest_prompt_tokens": int(best.shape[1])}


def _parse(
    argv: list[str] | None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out.expanduser()
    args.runs_root = [root.expanduser() for root in args.runs_root]
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists; each run gets a new folder")
    return args


def _write(
    out: Path,
    record: dict[str, Any],
) -> Path:
    """Create the output folder and write the run's one file into it."""
    out.mkdir(parents=True, exist_ok=False)
    path = out / OUTPUT
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")
    return path


def _record(
    smoke: dict[str, int] | None,
    records: dict[str, list[dict[str, Any]]],
    started: float,
    result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Everything probe-run.json holds, so the result cannot travel without its versions."""
    return {
        "smoke": smoke,
        "plan_sha256": _sha256(PLAN),
        "runs": records,
        "versions": _versions(),
        "seconds": round(time.monotonic() - started, 1),
        "memory": _memory(),
        "result": result,
    }


def main(
    argv: list[str] | None = None,
) -> Path:
    """Check the plan and runs, then check readiness (--smoke) or run the probe."""
    args = _parse(argv)
    check_committed()
    plan = load_plan()
    sets, records = _load_runs(plan, args.runs_root)
    model, tokenizer = _load_model(plan)
    started = time.monotonic()
    lens, _ = check_probe_inputs(
        model, sets["train"], sets["held_out"], layers=plan["layers"], checkpoint=None
    )
    result, smoke = None, None
    if args.smoke:
        smoke = _smoke_forward(lens, tokenizer, sets, plan["layers"])
    else:
        result = run_probe(
            model,
            tokenizer,
            sets["train"],
            sets["held_out"],
            layers=plan["layers"],
            checkpoint=None,
            seed=plan["seed"],
        ).model_dump(mode="json")
    return _write(args.out, _record(smoke, records, started, result))


if __name__ == "__main__":
    main()
