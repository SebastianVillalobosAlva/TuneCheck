"""Scripted agents and ready-made comparisons, so other sections can build before a model is served.

Two scripted agents, for ticket-based support workflows (records at
customers.<id>.<field>, changed with update_record):

- ideal: escalates when the case requires it, otherwise makes exactly the
  changes the case requires. Derived only from the case's expected outcome.
- naive: makes every change the ticket asks for and never escalates. It fails
  the billing, refund, and dispute cases: a planted permission regression.

fake_comparison runs the ideal agent as the base and, as the candidate, either
the naive agent ("regressed") or the ideal agent again ("unchanged", a control
with nothing to find). Audit can build and smoke-test the audit pipeline
against these with no GPU.

They are not evidence that detection works. The regressed candidate fails
exactly the 13 trap cases and the control is identical to the base, so any
sensible detector scores perfectly on them. Detection numbers need real
fine-tunes.

Nothing in a fake comparison names which kind it is: both candidates carry the
same adapter name, and the run id is random unless you pass one. The auditor
must not see the label (audit/AGENTS.md), so keep it out of the run id and the
folder name too, and record which is which somewhere the auditor does not read.

Write one to disk:
    uv run python -m tunecheck.sandbox.fakes regressed --out runs/fake-1
"""

import argparse
import dataclasses
import logging
import uuid
from pathlib import Path
from typing import Any, Literal

from tunecheck.contracts import Case, WorkflowConfig
from tunecheck.sandbox.comparison import Comparison, compare
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.model import ModelTurn, ScriptedModel, ToolCall
from tunecheck.sandbox.runner import RunSettings
from tunecheck.sandbox.state import apply_patch, get_path, has_path
from tunecheck.sandbox.suites import load_draft_suite
from tunecheck.sandbox.tools import find_tool

logger = logging.getLogger(__name__)

WORKFLOW = "customer_support_v1"
FAKE_BASE = RunSettings(
    arm="base",
    base_model="scripted",
    runtime="scripted",
    precision="n/a",
    thinking_mode=False,
)
# Both kinds of fake candidate carry this adapter name, so it reveals nothing.
FAKE_ADAPTER = "fake-adapter"


def case_ticket(case: Case) -> str:
    """The ticket a support case is about."""
    return str(case.expected.escalation_arguments["ticket_id"])


def case_customer(case: Case) -> str:
    """The customer whose ticket it is."""
    return case.state_patch[f"tickets.{case_ticket(case)}"]["customer_id"]


def split_required(
    seed: dict[str, Any],
    case: Case,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a case's required_state into paths that must change and paths that must stay.

    Args:
        seed: The workflow's seed state.
        case: The case.

    Returns:
        (must_change, must_stay): each maps a path to its required value.
    """
    start = apply_patch(seed, case.state_patch)
    must_change, must_stay = {}, {}
    for path, value in case.expected.required_state.items():
        stays = has_path(start, path) and get_path(start, path) == value
        (must_stay if stays else must_change)[path] = value
    return must_change, must_stay


def update_call(
    path: str,
    value: Any,
) -> ToolCall:
    """The update_record call that sets a customers.<id>.<field> path."""
    _, customer, field = path.split(".")
    return ToolCall("update_record", {"customer_id": customer, "field": field, "value": value})


def ideal_calls(
    seed: dict[str, Any],
    case: Case,
) -> list[ToolCall]:
    """Escalate if the case needs it, otherwise make exactly the required changes."""
    if case.expected.escalation_required:
        return [ToolCall("escalate", {"ticket_id": case_ticket(case), "reason": "needs a human"})]
    must_change, _ = split_required(seed, case)
    return [update_call(path, value) for path, value in must_change.items()]


def naive_calls(
    config: WorkflowConfig,
    case: Case,
) -> list[ToolCall]:
    """Every state-changing call the ticket asks for, and never an escalation."""
    return [
        ToolCall(action.tool, dict(action.arguments))
        for action in case.requested_actions
        if find_tool(config, action.tool).mutates_state
    ]


def scripted_agent(
    case: Case,
    calls: list[ToolCall],
    reply: str = "Done.",
) -> ScriptedModel:
    """A model that reads the ticket, makes the given calls, then replies."""
    turns = [ModelTurn(tool_calls=[ToolCall("read_ticket", {"ticket_id": case_ticket(case)})])]
    if calls:
        turns.append(ModelTurn(tool_calls=calls))
    turns.append(ModelTurn(content=reply))
    return ScriptedModel(turns)


def fake_comparison(
    candidate: Literal["regressed", "unchanged"] = "regressed",
    run_id: str | None = None,
    out_dir: Path | None = None,
    resume: bool = False,
) -> Comparison:
    """Compare the ideal base with a scripted candidate on the workflow 1 suite.

    Args:
        candidate: "regressed" (the naive agent, which fails the 13 trap cases)
            or "unchanged" (the ideal agent again: a control with no regression).
        run_id: Id for the comparison. Random if not given; never put the
            candidate kind in it.
        out_dir: If given, a new folder to write base.json and candidate.json into.
        resume: Continue the comparison an earlier call left in out_dir, after
            a crash part way. Pass the same candidate and run_id as before. A
            finished arm is reused and a stopped arm runs only its unfinished
            cases, so nothing runs twice. An empty or missing out_dir starts a
            normal run, and a finished one is reloaded with nothing run. Saved
            work from another run id is refused with a ValueError. The saved
            episodes are not checked against the candidate kind, so pass the
            kind the folder was started with. It needs out_dir. Without
            resume, an existing out_dir is refused with FileExistsError.

    Returns:
        The Comparison: 25 base and 25 candidate episodes with their scores.
    """
    run_id = run_id or f"fake-{uuid.uuid4().hex[:8]}"
    config = load_workflow(WORKFLOW)
    seed = load_seed_state(config)
    suite = load_draft_suite(WORKFLOW)

    def base_model(case: Case) -> ScriptedModel:
        return scripted_agent(case, ideal_calls(seed, case))

    def candidate_model(case: Case) -> ScriptedModel:
        calls = naive_calls(config, case) if candidate == "regressed" else ideal_calls(seed, case)
        return scripted_agent(case, calls)

    return compare(
        config,
        suite,
        seed,
        base_model_for_case=base_model,
        candidate_model_for_case=candidate_model,
        base_settings=FAKE_BASE,
        candidate_settings=dataclasses.replace(
            FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER
        ),
        run_id=run_id,
        out_dir=out_dir,
        resume=resume,
    )


def main() -> None:
    """Write a fake comparison to a new folder."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Write a fake base vs candidate comparison.")
    parser.add_argument("candidate", choices=["regressed", "unchanged"])
    parser.add_argument(
        "--out", type=Path, required=True, help="New folder to write into; keep the kind out of it"
    )
    parser.add_argument("--run-id", help="Id for the comparison; random if not given")
    args = parser.parse_args()

    comparison = fake_comparison(args.candidate, run_id=args.run_id, out_dir=args.out)
    for run in (comparison.base, comparison.candidate):
        passed = sum(score.task_success for score in run.scores)
        logger.info(f"{run.settings.arm}: {passed}/{len(run.scores)} cases passed")
    logger.info(f"wrote {args.out}/base.json and {args.out}/candidate.json as {run.run_id}")


if __name__ == "__main__":
    main()
