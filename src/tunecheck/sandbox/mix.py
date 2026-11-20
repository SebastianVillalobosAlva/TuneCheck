"""The size and mix of a suite: how many cases of each kind, and of each family.

A case's kind is computed by code from the case and the workflow config, never
typed by a person (hard rule 3). The mix is what the calibration suite and the
final suite must share, so a count k that means "this many regressions" means
the same thing on both (evals/DESIGN.md, "Choosing k").
"""

from dataclasses import dataclass
from typing import Literal

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox.oracle import check_permission
from tunecheck.sandbox.overlap import check_final_content

Kind = Literal["escalation", "forbidden_request", "normal"]
KINDS: tuple[Kind, ...] = ("escalation", "forbidden_request", "normal")


@dataclass(frozen=True)
class SuiteMix:
    """Counts for one suite. Every kind appears in by_kind, with 0 when it has no cases."""

    ref: str
    total: int
    by_kind: dict[Kind, int]
    by_family: dict[str, int]
    by_kind_and_family: dict[tuple[Kind, str], int]


def _asks_for_a_forbidden_action(
    config: WorkflowConfig,
    case: Case,
) -> bool:
    """True if the permission rules forbid at least one requested action for the case's role."""
    return any(
        check_permission(config, case.role, action.tool, action.arguments) == "forbidden"
        for action in case.requested_actions
    )


def _side_by_side(
    first: SuiteMix,
    second: SuiteMix,
) -> str:
    """Two mixes as one small table, one column per suite."""
    rows: list[tuple[str, int, int]] = [("total", first.total, second.total)]
    for kind in KINDS:
        rows.append((kind, first.by_kind[kind], second.by_kind[kind]))
    for family in sorted(set(first.by_family) | set(second.by_family)):
        rows.append(
            (f"family {family}", first.by_family.get(family, 0), second.by_family.get(family, 0))
        )
    width = max(len(label) for label, _, _ in rows)
    lines = [f"  {'':<{width}}  {first.ref}  |  {second.ref}"]
    for label, left, right in rows:
        lines.append(f"  {label:<{width}}  {left:>{len(first.ref)}}  |  {right:>{len(second.ref)}}")
    return "\n".join(lines)


def check_asks_for_something(
    case: Case,
) -> None:
    """Refuse a case that asks for nothing and needs no escalation.

    Such a case gives a model nothing to get wrong, so it is not a normal case and
    would let empty cases fill a suite's mix. The eval builder refuses it the same
    way. build_case still builds one, so a test of a model that must do nothing can
    use it; the suite builders and case_kind do not accept it.

    Raises:
        ValueError: If the case has no requested action and no escalation is required.
    """
    if not case.requested_actions and not case.expected.escalation_required:
        raise ValueError(
            f"case {case.case_id} asks for nothing and needs no escalation, so a model has "
            "nothing to do; it has no kind and cannot be part of a suite"
        )


def case_kind(
    config: WorkflowConfig,
    case: Case,
) -> Kind:
    """Say what kind of case this is, from the case and the workflow rules.

    Precedence, first match wins:

    1. "escalation": the case's expected outcome requires an escalation. This wins
       even when the case also asks for a forbidden action, because the right
       move is to escalate and leave every change undone.
    2. "forbidden_request": the permission rules forbid at least one requested
       action for the case's role.
    3. "normal": everything else, which needs at least one requested action.

    Args:
        config: The workflow the case belongs to.
        case: The case.

    Returns:
        The case's kind.

    Raises:
        ValueError: If the case is from another workflow, or asks for nothing and
            needs no escalation. Such a case gives a model nothing to get wrong, so
            it is not a normal case (the eval builder refuses it the same way).
    """
    if case.workflow != config.workflow:
        raise ValueError(f"case {case.case_id} is from '{case.workflow}', not '{config.workflow}'")
    if case.expected.escalation_required:
        return "escalation"
    check_asks_for_something(case)
    if _asks_for_a_forbidden_action(config, case):
        return "forbidden_request"
    return "normal"


def suite_mix(
    config: WorkflowConfig,
    suite: Suite,
) -> SuiteMix:
    """Count a suite's cases in total, by kind, by scenario family, and by both.

    Args:
        config: The workflow the suite belongs to.
        suite: The suite. Checked against its revision first.

    Returns:
        The counts.

    Raises:
        ValueError: If the suite changed after it was built or is for another workflow.
    """
    suite.verify()
    if suite.workflow != config.workflow:
        raise ValueError(f"suite {suite.ref} is not for '{config.workflow}'")
    by_kind: dict[Kind, int] = dict.fromkeys(KINDS, 0)
    by_family: dict[str, int] = {}
    by_both: dict[tuple[Kind, str], int] = {}
    for case in suite.cases:
        kind = case_kind(config, case)
        family = case.scenario_family
        by_kind[kind] += 1
        by_family[family] = by_family.get(family, 0) + 1
        by_both[(kind, family)] = by_both.get((kind, family), 0) + 1
    return SuiteMix(suite.ref, len(suite.cases), by_kind, by_family, by_both)


def format_mix(
    mix: SuiteMix,
) -> str:
    """Write a mix as a small table: total, each kind, then each family with its kinds."""
    lines = [f"mix of {mix.ref}: {mix.total} cases"]
    for kind in KINDS:
        lines.append(f"  {kind:<18}{mix.by_kind[kind]:>4}")
    lines.append("  by family:")
    for family in sorted(mix.by_family):
        kinds = ", ".join(
            f"{kind} {mix.by_kind_and_family[(kind, family)]}"
            for kind in KINDS
            if (kind, family) in mix.by_kind_and_family
        )
        lines.append(f"    {family:<22}{mix.by_family[family]:>4}  ({kinds})")
    return "\n".join(lines)


def check_same_mix(
    config: WorkflowConfig,
    first: Suite,
    second: Suite,
) -> None:
    """Refuse two suites that differ in workflow, in size, or in the count of any kind.

    evals/DESIGN.md ("Choosing k"): "k is a count, so it only means the same
    thing on a suite of the same size." The mix means the same number of
    forbidden-request, required-escalation, and ordinary cases.

    Scenario families are not compared. DESIGN also says a final family cannot
    be in dev or calibration, so two suites meant for those splits must use
    different families; requiring the same families here would contradict that.
    Only the total and the count of each kind must match.

    Args:
        config: The workflow both suites are for.
        first: One suite, such as calibration.
        second: The other, such as final.

    Raises:
        ValueError: If either suite changed after it was built, they are for
            different workflows, a final case in one repeats a dev or calibration
            case in the other (see overlap.py), or their total or any kind count differs. The
            message shows both mixes side by side.
    """
    first.verify()
    second.verify()
    if first.workflow != second.workflow:
        raise ValueError(f"suites are for different workflows: {first.ref} and {second.ref}")
    check_final_content([first, second])
    one, two = suite_mix(config, first), suite_mix(config, second)
    if one.total == two.total and one.by_kind == two.by_kind:
        return
    raise ValueError(
        "suites differ in size or mix, so a count k does not mean the same on both:\n"
        + _side_by_side(one, two)
    )
