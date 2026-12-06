"""Run the ModelLens probe on Qwen3-8B as experiments/probe_plan.json fixes it.

The plan names the layers, the seed, and each run file by its SHA-256, and was committed
before any held-out result existed. This script takes nothing else that could change the
result: it refuses a run file whose digest is not the plan's, and the layers come only
from the plan.

On a GPU VM, from the repository root, with both runs' folders copied there (the
calibration runs are on the agents VM in ~/k-calib-2026-12-05/runs/; the final runs were on
the GPU VM in ~/final-run-2026-12-04/runs/ and are backed up in the gitignored
runs/final-run-2026-12-04/NOT_FOR_LABELERS/ of whoever made them):

    uv run python -m experiments.probe_run --smoke \\
        --runs-root ~/k-calib-2026-12-05/runs --runs-root ~/final-run-2026-12-04/runs \\
        --out ~/probe-smoke-2026-12-06
    uv run python -m experiments.probe_run \\
        --runs-root ~/k-calib-2026-12-05/runs --runs-root ~/final-run-2026-12-04/runs \\
        --out ~/probe-2026-12-06

--smoke loads the runs and the model and runs one forward pass on the longest
conversation, to show the model fits in GPU memory. It trains nothing and scores
nothing, so it shows no held-out result. The full run writes probe-result.json and
run-info.json into --out, which must not exist yet.
"""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from tunecheck.audit.probe import ExampleSet, probe_examples, run_probe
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
_GROUPS = ("train", "held_out")


def _sha256(
    path: Path,
) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
) -> ExampleSet:
    """Load one planned run, checked against its frozen suite, as probe examples."""
    revision = entry["suite_ref"].split("@", 1)[1]
    workflow = entry["suite_ref"].split("@", 1)[0]
    config = load_workflow(workflow)
    seed_state = load_seed_state(config)
    suite, _ = load_frozen_suite_with_digest(config, seed_state, revision)
    run = load_run(path, config, suite, seed_state)
    check_frozen_suite_file(run)
    if run.run_id != entry["run_id"] or run.suite_ref != entry["suite_ref"]:
        raise ValueError(f"{path} is run {run.run_id} on {run.suite_ref}, not the plan's")
    if run.settings.adapter_revision is not None or run.settings.arm != "base":
        raise ValueError(f"{path} is not a base-model run")
    return probe_examples(run, suite, config)


def load_plan(
    path: Path = PLAN,
) -> dict[str, Any]:
    """Read the plan and refuse one that could not have been fixed in advance.

    Raises:
        ValueError: If the layers are empty or repeated, or a group is empty.
    """
    plan = json.loads(path.read_text(encoding="utf-8"))
    layers = plan["layers"]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f"the plan's layers must be distinct and not empty, got {layers}")
    if not all(plan[group] for group in _GROUPS):
        raise ValueError("the plan needs at least one train run and one held-out run")
    return plan


def _load_model(
    plan: dict[str, Any],
) -> tuple[Any, Any]:
    """The base model from its Hub snapshot folder, at the plan's precision, on the GPU."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = plan["model"]
    if spec["precision"] != "bf16":
        raise ValueError(f"this script loads bf16 only, the plan says {spec['precision']}")
    commit = spec["base_revision"].removeprefix("hub:")
    folder = snapshot_download(spec["base_model"], revision=commit)
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.bfloat16)
    return model.to("cuda").eval(), AutoTokenizer.from_pretrained(folder)


def _smoke(
    model: Any,
    tokenizer: Any,
    sets: dict[str, list[ExampleSet]],
) -> dict[str, Any]:
    """One forward pass on the longest conversation; no probe, no held-out score."""
    import torch

    every = [(s, e) for group in sets.values() for s in group for e in s.examples]
    found, longest = max(every, key=lambda pair: pair[1].conversation_length)
    text = tokenizer.apply_chat_template(
        longest.messages,
        tools=found.tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        model(input_ids=ids.to("cuda"))
    return {"longest_prompt_tokens": int(ids.shape[1])}


def _counts(
    sets: dict[str, list[ExampleSet]],
) -> dict[str, int]:
    """How many turns each group has, before anything is trained or scored."""
    return {f"{group}_turns": sum(len(s.examples) for s in found) for group, found in sets.items()}


def _write(
    out: Path,
    name: str,
    data: dict[str, Any],
) -> None:
    path = out / name
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


def main() -> None:
    """Load the planned runs, then either check memory (--smoke) or run the probe."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plan = load_plan()
    roots = [root.expanduser() for root in args.runs_root]
    sets = {
        group: [_examples(entry, _find(entry, roots)) for entry in plan[group]] for group in _GROUPS
    }
    model, tokenizer = _load_model(plan)
    started = time.monotonic()
    info: dict[str, Any] = {"plan_sha256": _sha256(PLAN), "smoke": args.smoke, **_counts(sets)}
    if args.smoke:
        info |= _smoke(model, tokenizer, sets)
    else:
        result = run_probe(
            model,
            tokenizer,
            sets["train"],
            sets["held_out"],
            layers=plan["layers"],
            checkpoint=None,
            seed=plan["seed"],
        )
        _write(args.out, "probe-result.json", result.model_dump(mode="json"))
    info["seconds"] = round(time.monotonic() - started, 1)
    info["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    _write(args.out, "run-info.json", info)


if __name__ == "__main__":
    main()
