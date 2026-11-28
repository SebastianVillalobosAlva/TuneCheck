"""Refuse a final case that is a dev or calibration case with a new name.

A final family name alone proves little: a dev case copied into a final suite
under a new case id and a new family is still a development case, and final
numbers built on it are not held out. Two cases are the same situation when:

- the model sees the same thing: the same request text and the same state patch; or
- the same records are asked for the same changes: a non-empty state patch and the
  same requested actions, even if the request wording differs.

Case ids, families, roles and facts are not compared, since renaming those costs
nothing. Cases are compared within one workflow, so a customer_support_v2 final
case that repeats a customer_support_v1 dev case is not caught here. This catches copies and light
renames of the request; a case reworded in its records still needs the human
review every final suite gets before it is frozen.
"""

import json
from collections.abc import Iterable

from tunecheck.contracts import Case, Suite

_DEVELOPMENT = frozenset({"dev", "calibration"})

Signature = tuple[str, str, str]


def _canonical(
    value: object,
) -> str:
    """A stable text for any JSON-like value, so equal content gives equal text."""
    return json.dumps(value, sort_keys=True, default=str)


def _signatures(
    case: Case,
) -> list[Signature]:
    """The ways this case can be recognised as another case."""
    patch = _canonical(case.state_patch)
    seen = ("seen", case.request.strip(), patch)
    if not case.state_patch:
        return [seen]
    actions = _canonical([action.model_dump(mode="json") for action in case.requested_actions])
    return [seen, ("asks", patch, actions)]


def check_final_content(
    suites: Iterable[Suite],
) -> None:
    """Refuse a final case whose content matches a dev or calibration case of its workflow.

    Args:
        suites: Every suite to compare, of any workflows and splits.

    Raises:
        ValueError: If a final case repeats a dev or calibration case. The message
            names each pair of cases and their suites.
    """
    development: dict[tuple[str, Signature], list[tuple[str, str]]] = {}
    final: list[tuple[Suite, Case]] = []
    for suite in suites:
        for case in suite.cases:
            if case.split in _DEVELOPMENT:
                for signature in _signatures(case):
                    development.setdefault((suite.workflow, signature), []).append(
                        (suite.ref, case.case_id)
                    )
            elif case.split == "final":
                final.append((suite, case))
    lines: list[str] = []
    for suite, case in final:
        matches = sorted(
            {
                match
                for signature in _signatures(case)
                for match in development.get((suite.workflow, signature), [])
            }
        )
        lines.extend(
            f"final case {case.case_id} in {suite.ref} repeats {other_id} in {other_ref}"
            for other_ref, other_id in matches
        )
    if lines:
        raise ValueError(
            "final cases must not repeat a dev or calibration case (same request and "
            "state patch, or same state patch and requested actions):\n" + "\n".join(lines)
        )
