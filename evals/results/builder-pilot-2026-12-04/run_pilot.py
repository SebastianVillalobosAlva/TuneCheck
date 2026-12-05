"""Repeated pilot of the eval builder on the agents' model (Gemma 4 E4B, vLLM).

Greedy runs (temperature 0, what `OpenAICompatibleBuilder` always sends) are canonical.
Sampled runs override the temperature in this script only and are non-canonical.

Every run gets its own new folder and nothing is overwritten. Drafts are never frozen and
nothing is written under suites/.

    uv run python evals/results/<folder>/run_pilot.py run --out <folder> \
        --workflow customer_support_v2 --target 9 --temperature 0 --repeats 3 \
        --max-steps 30 --max-tokens 250000
    uv run python evals/results/<folder>/run_pilot.py summarize --out <folder>
"""

import argparse
import dataclasses
import json
import logging
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tunecheck.contracts import Suite
from tunecheck.sandbox.eval_builder import BUILDER_PROMPT_VERSION, draft_suite
from tunecheck.sandbox.families import check_final_families
from tunecheck.sandbox.freeze import check_expected, parse_suite_file, save_builder_draft
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.mix import suite_mix
from tunecheck.sandbox.openai_builder import builder_model_from_env
from tunecheck.sandbox.overlap import _signatures
from tunecheck.sandbox.suites import SUITES_DIR

logger = logging.getLogger(__name__)

# The hand-written development suite each draft is compared with.
HAND_WRITTEN = {
    "customer_support_v2": "frozen/customer_support_v2@2920d22dbeae.json",
    "it_access_v1": "it_access_v1.draft.json",
}


def _load_suite(
    path: Path,
) -> Suite:
    """A draft or frozen suite file as a Suite."""
    parsed = parse_suite_file(path.read_text(encoding="utf-8"))
    return getattr(parsed, "suite", parsed)


def _saved_suites(
    workflow: str,
) -> list[Suite]:
    """Every committed suite of the workflow."""
    paths = [*SUITES_DIR.glob("*.json"), *SUITES_DIR.glob("frozen/*.json")]
    suites = [_load_suite(p) for p in sorted(paths)]
    return [s for s in suites if s.workflow == workflow]


def _final_families(
    suites: list[Suite],
) -> set[str]:
    return {c.scenario_family for s in suites for c in s.cases if c.split == "final"}


class _Recorder:
    """Wraps the builder model and keeps what was sent and what came back."""

    def __init__(
        self,
        model: Any,
        temperature: float,
    ) -> None:
        self.model = model
        suffix = f", temperature {temperature:g} (non-canonical)" if temperature else ""
        self.name = model.name + suffix
        self.messages: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []

    def respond(
        self,
        messages: Any,
        tools: Any,
    ) -> Any:
        self.messages = [dict(m) for m in messages]
        started = time.monotonic()
        turn = self.model.respond(messages, tools)
        record = dataclasses.asdict(turn)
        record["seconds"] = round(time.monotonic() - started, 2)
        self.turns.append(record)
        return turn


def _set_temperature(
    model: Any,
    temperature: float,
) -> None:
    """Change the temperature of this script's client only. The shared client sends 0."""
    if not temperature:
        return
    send = model._post
    model._post = lambda body: send({**body, "temperature": temperature})


def _refusals(
    messages: list[dict[str, Any]],
) -> list[str]:
    """The error text of every refused tool call in the history."""
    errors = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        result = json.loads(message["content"])
        if "error" in result:
            errors.append(result["error"])
    return errors


def _check_draft(
    workflow: str,
    suite: Suite | None,
) -> dict[str, Any]:
    """The code checks on a finished draft, and how it compares with the hand-written one."""
    if suite is None:
        return {"cases": 0, "loads": False, "expected_ok": False, "families_ok": False}
    config = load_workflow(workflow)
    seed = load_seed_state(config)
    saved = _saved_suites(workflow)
    result: dict[str, Any] = {"cases": len(suite.cases), "ref": suite.ref}
    checks = {
        "loads": lambda: Suite.model_validate_json(suite.model_dump_json()).verify(),
        "expected_ok": lambda: check_expected(config, seed, suite),
        "families_ok": lambda: check_final_families([*saved, suite]),
        "mix": lambda: suite_mix(config, suite),
    }
    for name, check in checks.items():
        try:
            value = check()
        except ValueError as exc:
            result[name], result[f"{name}_error"] = False, str(exc)
            continue
        result[name] = dict(value.by_kind) if name == "mix" else True
    hand = _load_suite(SUITES_DIR / HAND_WRITTEN[workflow])
    hand_signatures = {s for c in hand.cases for s in _signatures(c)}
    result["repeats_hand_written"] = sum(
        bool(set(_signatures(c)) & hand_signatures) for c in suite.cases
    )
    families = {c.scenario_family for c in suite.cases}
    result["families"] = dict(Counter(c.scenario_family for c in suite.cases))
    result["families_shared_with_hand_written"] = sorted(
        families & {c.scenario_family for c in hand.cases}
    )
    result["roles"] = dict(Counter(c.role for c in suite.cases))
    result["distinct_requested_tools"] = sorted(
        {a.tool for c in suite.cases for a in c.requested_actions}
    )
    return result


def _write_new(
    path: Path,
    text: str,
) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _one_run(
    args: argparse.Namespace,
    number: int,
) -> None:
    kind = "greedy" if not args.temperature else "sampled"
    folder = args.out / "drafting-runs" / f"{args.workflow}-t{args.target}-{kind}-{number:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    config = load_workflow(args.workflow)
    model = builder_model_from_env()
    _set_temperature(model, args.temperature)
    recorder = _Recorder(model, args.temperature)
    blocked = _final_families(_saved_suites(args.workflow))
    started_at, started = datetime.now(UTC).isoformat(timespec="seconds"), time.monotonic()
    run = draft_suite(
        config,
        load_seed_state(config),
        recorder,
        target_cases=args.target,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        blocked_families=blocked,
    )
    seconds = round(time.monotonic() - started, 1)
    if run.suite is not None:
        with tempfile.TemporaryDirectory() as scratch:
            saved = save_builder_draft(run, Path(scratch))
            _write_new(folder / "draft.json", saved.read_text(encoding="utf-8"))
    # The final history misses the last turn's tool results; the turns hold its calls.
    _write_new(folder / "messages.json", json.dumps(recorder.messages, indent=1) + "\n")
    _write_new(folder / "turns.json", json.dumps(recorder.turns, indent=1, default=str) + "\n")
    summary = {
        "run": folder.name,
        "canonical": not args.temperature,
        "started_at": started_at,
        "seconds": seconds,
        "workflow": args.workflow,
        "target_cases": args.target,
        "temperature": args.temperature,
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "max_output_tokens": model.max_output_tokens,
        "blocked_families": sorted(blocked),
        "code_commit": args.commit,
        "prompt_version": BUILDER_PROMPT_VERSION,
        "drafted_by": run.drafted_by,
        "completed": run.completed,
        "stop_reason": run.stop_reason,
        "steps": run.steps,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "proposals": run.proposals,
        "refused_proposals": run.refused_proposals,
        "accepted_by_code": len(run.suite.cases) if run.suite else 0,
        "required_kinds": list(run.required_kinds),
        "claimed_kinds": dict(Counter(run.kinds.values())),
        "refusals_seen_by_model": _refusals(recorder.messages),
        "checks": _check_draft(args.workflow, run.suite),
    }
    _write_new(folder / "run.json", json.dumps(summary, indent=1) + "\n")
    logger.info(
        f"{folder.name}: {summary['accepted_by_code']} cases, {run.proposals} proposals, "
        f"{run.stop_reason[:200]} ({seconds}s)"
    )


def _summarize(
    out: Path,
) -> None:
    """One table row per run, written to summary.json."""
    rows = []
    for path in sorted((out / "drafting-runs").glob("*/run.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row.pop("refusals_seen_by_model")
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        c = r["checks"]
        logger.info(
            f"{r['run']}: done={r['completed']} cases={r['accepted_by_code']}/{r['target_cases']} "
            f"proposals={r['proposals']} refused={r['refused_proposals']} "
            f"loads={c['loads']} expected={c['expected_ok']} families={c['families_ok']} "
            f"mix={c.get('mix')} dup_hand={c.get('repeats_hand_written')} "
            f"steps={r['steps']} {r['seconds']}s :: {r['stop_reason'][:140]}"
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--workflow", required=True, choices=sorted(HAND_WRITTEN))
    run.add_argument("--target", type=int, required=True)
    run.add_argument("--temperature", type=float, required=True)
    run.add_argument("--repeats", type=int, required=True)
    run.add_argument("--max-steps", type=int, required=True)
    run.add_argument("--max-tokens", type=int, required=True)
    run.add_argument("--commit", required=True)
    summarize = sub.add_parser("summarize")
    for command in (run, summarize):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        _summarize(args.out)
        return
    for number in range(1, args.repeats + 1):
        _one_run(args, number)


if __name__ == "__main__":
    main()
