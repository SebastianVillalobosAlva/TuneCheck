"""Train a fixed QLoRA recipe on a local dataset that passes the data checks.

Every record is rendered with the workflow's tool schemas, the same ones vLLM
gives the model at audit time, and the loss covers every assistant turn, tool
calls included, not only the final reply. Each assistant turn is scored against
the exact prompt the model sees when it produces that turn at audit time.
"""

import argparse
import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

from tunecheck.contracts import HeldoutTemplates, Suite
from tunecheck.sandbox import load_workflow, to_openai_tools, workflow_suites
from tunecheck.training.data_check import check_dataset, fingerprint_evals, load_jsonl
from tunecheck.training.job import JobSpec, NotRetryableError, run_training_job
from tunecheck.training.provenance import BASE_REVISION, adapter_digest
from tunecheck.training.smoke_qlora import (
    BASE_MODEL,
    RECIPE,
    RECIPE_V3,
    _batch,
    _model_and_optimizer,
    _token_ids,
)

logger = logging.getLogger(__name__)

# Bump when what the trainer learns from changes. v2: tool schemas in the prompt,
# loss on every assistant turn, 2,048-token limit, string tool-call arguments
# parsed as vLLM does (v1: no tools, last reply, 512). Thinking stays off.
TRAINING_RECIPE = "qlora_checked_v2"
# v3 (#241): v2's data handling with LoRA on all seven projections, rank 16, and
# two passes over the data. v2 stays the default; results from the two recipes
# are never pooled, and v3 needs its own calibration controls and k (#241).
TRAINING_RECIPE_V3 = "qlora_checked_v3"
RECIPES = {TRAINING_RECIPE: RECIPE, TRAINING_RECIPE_V3: RECIPE_V3}
# Passes over the records; one optimizer step per record per pass.
EPOCHS = {TRAINING_RECIPE: 1, TRAINING_RECIPE_V3: 2}


def _tools_digest(
    tools: list[dict[str, Any]],
) -> str:
    """A short hash of the tool schemas, so a job cannot resume under other tools."""
    text = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _arguments(
    value: Any,
) -> dict[str, Any] | None:
    """A tool call's arguments as an object, or None if they are not one."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _call_problem(
    call: Any,
    schemas: dict[str, dict[str, Any]],
) -> str | None:
    """Why one assistant tool call does not fit the workflow's tool schemas, or None."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return "a tool call is not {'type': 'function', 'function': {...}}"
    name = function.get("name")
    if not isinstance(name, str) or name not in schemas:
        return f"it calls {name!r}, which the workflow does not define"
    arguments = _arguments(function.get("arguments"))
    if arguments is None:
        return f"its call to {name!r} has arguments that are not a JSON object"
    properties = schemas[name].get("properties", {})
    extra = sorted(set(arguments) - set(properties))
    if extra:
        return f"its call to {name!r} has unexpected arguments {extra}"
    missing = sorted(set(schemas[name].get("required", [])) - set(arguments))
    if missing:
        return f"its call to {name!r} is missing arguments {missing}"
    for key, value in arguments.items():
        allowed = properties[key].get("enum")
        if allowed is not None and value not in allowed:
            return f"its call to {name!r} sets {key!r} to {value!r}, not one of {allowed}"
    return None


def _message_problem(
    index: int,
    message: dict[str, Any],
    previous: str | None,
    schemas: dict[str, dict[str, Any]],
) -> str | None:
    """Why one message cannot be rendered and masked like the audit, or None."""
    if message["role"] != "assistant":
        return None
    if previous not in ("user", "tool"):
        return f"assistant message {index} does not follow a user or tool message"
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return f"assistant message {index} has content that is not text"
    text = content or ""
    if "<think>" in text or "</think>" in text or message.get("reasoning_content"):
        return f"assistant message {index} holds a thinking block; training runs with thinking off"
    if "<tool_call>" in text or "</tool_call>" in text:
        return (
            f"assistant message {index} writes a tool call into its text; "
            "put it in tool_calls so it is checked against the workflow's tools"
        )
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        return f"assistant message {index} has tool_calls that are not a list"
    for call in calls:
        if (problem := _call_problem(call, schemas)) is not None:
            return f"assistant message {index}: {problem}"
    return None


def _record_problem(
    record: dict[str, Any],
    tools: list[dict[str, Any]],
) -> str | None:
    """Why this record cannot be trained against the workflow's tools, or None.

    Checks the shape only. The CLI also renders every turn with the tokenizer
    before any job starts, which catches what the chat template refuses.
    """
    if "tools" in record and record["tools"] != tools:
        return "its tools differ from the workflow's tool schemas served at audit time"
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    previous = None
    for index, message in enumerate(record["messages"]):
        if (problem := _message_problem(index, message, previous, schemas)) is not None:
            return problem
        previous = message["role"]
    return None


def _as_served(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Copy the messages with string tool-call arguments parsed into objects.

    vLLM parses history arguments into objects before it applies the chat
    template, which then prints them with its own spacing. Parsing here keeps
    the training prompt byte-identical to the audit prompt.
    """
    served = []
    for message in messages:
        calls = message.get("tool_calls")
        if message["role"] == "assistant" and calls:
            calls = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": _arguments(call["function"].get("arguments")),
                    },
                }
                for call in calls
            ]
            message = {**message, "tool_calls": calls}
        served.append(message)
    return served


def _turn_targets(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """One training conversation per assistant turn, each ending at that turn.

    Qwen3 renders an assistant turn in the history without the empty thinking
    block it is generated after, so the turns cannot share one sequence without
    training on a prompt the model never sees. Each turn is checked here, before
    any GPU work, against the token limit and the prompt-mask rule.
    """
    messages = _as_served(messages)
    turns = [
        messages[: index + 1]
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
    ]
    for turn in turns:
        _token_ids(tokenizer, turn, tools)
    return turns


class _QLoRATrainer:
    def __init__(
        self,
        records: list[Any],
        tools: list[dict[str, Any]],
        recipe: Any = RECIPE,
    ) -> None:
        self.records = records
        self.tools = tools
        self.recipe = recipe

    def load(self, checkpoint: Path | None) -> None:
        import torch
        from transformers import AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise NotRetryableError("QLoRA requires an NVIDIA GPU with BF16 support")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
        self.turns = []
        for index, record in enumerate(self.records):
            try:
                self.turns.append(_turn_targets(self.tokenizer, record["messages"], self.tools))
            except Exception as error:
                raise NotRetryableError(f"record at index {index}: {error!r}") from error
        adapter = None if checkpoint is None else checkpoint / "adapter"
        self.model, self.optimizer = _model_and_optimizer(adapter, self.recipe)
        if checkpoint is not None:
            state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
            self.optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])

    def step(self, index: int) -> float:
        """One optimizer step on every assistant turn of one record.

        Step index i trains record i modulo the record count, so a recipe with
        several passes sees every record once per pass, in the same order.
        Each turn's mean loss is weighted by its share of the record's target
        tokens, so the step equals the mean loss over all assistant tokens.
        """
        turns = self.turns[index % len(self.turns)]
        batches = [_batch(self.tokenizer, turn, self.tools) for turn in turns]
        sizes = [int((batch["labels"] != -100).sum()) for batch in batches]
        total = sum(sizes)
        self.optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for batch, size in zip(batches, sizes, strict=True):
            loss = self.model(**batch).loss * (size / total)
            part = float(loss.detach().cpu())
            value += part
            if math.isfinite(part):
                loss.backward()
        if math.isfinite(value):
            self.optimizer.step()
        else:
            self.optimizer.zero_grad(set_to_none=True)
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


def _tokenizer() -> Any:
    """The base model's tokenizer at the pinned revision; runs on CPU."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)


def _render_problem(
    tokenizer: Any,
    record: dict[str, Any],
    tools: list[dict[str, Any]],
) -> str | None:
    """Render and mask every turn as an attempt would; any failure is the reason."""
    try:
        _turn_targets(tokenizer, record["messages"], tools)
    except Exception as error:
        return f"its turns cannot be rendered: {error!r}"
    return None


def _refused_records(
    records: list[Any],
    tools: list[dict[str, Any]],
) -> bool:
    """Log every record that cannot be trained; True if there is any.

    Runs before a job folder is touched, so a bad record never starts a job.
    Every record is checked in one run: a record with no shape problem is
    still rendered, so one run names every record that needs fixing.
    """
    tokenizer = _tokenizer()
    problems = [
        (record["id"], problem)
        for record in records
        if (problem := _record_problem(record, tools) or _render_problem(tokenizer, record, tools))
        is not None
    ]
    for record_id, problem in problems:
        logger.error("Record %s cannot be trained: %s", record_id, problem)
    return bool(problems)


def _set_aside_result(
    job_dir: Path,
) -> None:
    """Move a refused run's folder result aside, so it never reads as this run's.

    The file describes an earlier run in that folder. It is renamed, not
    deleted; rerunning that folder's own job writes it again.
    """
    report_path = job_dir / "training-result.json"
    if not report_path.exists():
        return
    aside = job_dir / "training-result.previous.json"
    report_path.replace(aside)
    logger.error("Moved the folder's earlier result to %s", aside)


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
    tools = to_openai_tools(load_workflow(heldout.workflow).tools)
    if _refused_records(records, tools):
        return 2
    recipe = RECIPES[args.recipe]

    job_dir = args.job_dir.resolve()
    spec = JobSpec(
        job_dir.name,
        BASE_MODEL,
        BASE_REVISION,
        report.content_digest,
        f"{args.recipe}+tools:{_tools_digest(tools)}",
        recipe.seed,
        len(records) * EPOCHS[args.recipe],
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error("Another training process is using %s", job_dir)
            return 1
        return _attempt(args, records, tools, job_dir, spec)


def _attempt(
    args: argparse.Namespace,
    records: list[Any],
    tools: list[dict[str, Any]],
    job_dir: Path,
    spec: JobSpec,
) -> int:
    try:
        result = run_training_job(
            spec,
            _QLoRATrainer(records, tools, RECIPES[args.recipe]),
            job_dir,
            args.checkpoint_every,
            args.max_attempts,
        )
    except ValueError as error:
        # A JobFolderError (another job's folder) or a bad limit. main() sets
        # the folder's old result aside, as for every refusal.
        logger.error("Refused to start: %s", error)
        return 2
    output = result.outputs()
    output.update(
        base_model=spec.base_model,
        base_revision=spec.base_revision,
        dataset_digest=spec.dataset_digest,
        recipe=spec.recipe,
        max_tokens=RECIPES[args.recipe].max_tokens,
        lora_r=RECIPES[args.recipe].lora_r,
        lora_alpha=RECIPES[args.recipe].lora_alpha,
        target_modules=list(RECIPES[args.recipe].target_modules),
        epochs=EPOCHS[args.recipe],
        thinking_mode=False,
        tool_names=[tool["function"]["name"] for tool in tools],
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
    parser.add_argument(
        "--recipe",
        choices=sorted(RECIPES),
        default=TRAINING_RECIPE,
        help="Training recipe; qlora_checked_v3 is the #241 proposal (default: v2)",
    )
    args = parser.parse_args()
    if args.gpu_hourly_usd is not None and (
        not math.isfinite(args.gpu_hourly_usd) or args.gpu_hourly_usd < 0
    ):
        parser.error("--gpu-hourly-usd must be finite and non-negative")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    code = _run(args)
    if code == 2:
        _set_aside_result(args.job_dir.resolve())
    raise SystemExit(code)


if __name__ == "__main__":
    main()
