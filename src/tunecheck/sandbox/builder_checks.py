"""Checks only the eval builder applies, on top of what every case must pass.

A drafted case can be well formed, with a computed outcome, and still be one no
model could solve, or one whose text and fixed fields disagree. These checks refuse
four such kinds:

- literal quote marks inside the records it adds (`quote_problem`),
- an id or a new value the model under test has no way to learn (`unreadable_problem`),
  and
- punctuation touching a value to be written, which a model could copy and then fail
  exact scoring (`punctuation_problem`, the same rule as for hand-written drafts), and
- a money amount in the text that the case's amount fact does not match
  (`amount_problem`): the request says $250 and the fact records 200.

The model under test sees the request, and can read a record once it knows the
record's id. So it can learn what the request says, plus what is in any record
named by the request or by another record it can already read.

`request_with_new_ids` and `patch_with_linked_ids` are the two things here that change
a case before the checks run: the first names the case's new record in the request, the
second writes into that record the id of the record it is about (an access request's
`employee_id`) when the model left the field out.

Used by: `eval_builder.py`.
"""

import re
from typing import Any

from tunecheck.contracts import (
    AppendEffect,
    Case,
    ReadEffect,
    SetFieldEffect,
    WorkflowConfig,
)
from tunecheck.sandbox.state import apply_patch
from tunecheck.sandbox.suites import check_values_stand_alone
from tunecheck.sandbox.tools import find_tool

_MAX_QUOTED = 5
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_MONEY = re.compile(rf"\$\s?({_NUMBER})|\b({_NUMBER})\s*(?:dollars|USD)\b", re.IGNORECASE)


def _quoted(
    node: Any,
    path: str,
) -> list[str]:
    """Where a patch holds quote characters: any key with one, or text wrapped in them."""
    if isinstance(node, str):
        wrapped = len(node) > 1 and node[0] == node[-1] == '"' and node.count('"') == 2
        return [path] if wrapped else []
    if isinstance(node, list):
        return [found for item in node for found in _quoted(item, path)]
    if not isinstance(node, dict):
        return []
    found = []
    for key, value in node.items():
        inner = f"{path}.{key}" if path else key
        found += [inner] if '"' in key else _quoted(value, inner)
    return found


def _strings_in(
    data: Any,
) -> list[str]:
    """Every string value nested in data. Keys are left out."""
    if isinstance(data, str):
        return [data]
    if isinstance(data, dict):
        return [text for item in data.values() for text in _strings_in(item)]
    if isinstance(data, list):
        return [text for item in data for text in _strings_in(item)]
    return []


def _shown(
    value: str,
    texts: list[str],
) -> bool:
    """Whether some text holds the value as its own word, so T1 is not found in T10."""
    before = r"(?<!\w)" if re.match(r"\w", value) else ""
    after = r"(?!\w)" if re.search(r"\w$", value) else ""
    word = re.compile(f"{before}{re.escape(value)}{after}")
    return any(word.search(text) for text in texts)


def _readable_texts(
    config: WorkflowConfig,
    state: dict[str, Any],
    request: str,
) -> list[str]:
    """The request, and the text of every record the model under test can find from it."""
    records = [
        (tool.effect.collection, record_id, record)
        for tool in config.tools
        if isinstance(tool.effect, ReadEffect)
        and isinstance(state.get(tool.effect.collection), dict)
        for record_id, record in state[tool.effect.collection].items()
    ]
    texts = [request]
    opened: set[tuple[str, str]] = set()
    found = True
    while found:
        found = False
        for collection, record_id, record in records:
            if (collection, record_id) not in opened and _shown(record_id, texts):
                opened.add((collection, record_id))
                texts += _strings_in(record)
                found = True
    return texts


def _asked_values(
    config: WorkflowConfig,
    case: Case,
) -> list[tuple[str, str]]:
    """Each value a requested action writes, with where it is: a set value or an appended one."""
    values = []
    for index, action in enumerate(case.requested_actions):
        spec = find_tool(config, action.tool)
        effect = spec.effect if spec else None
        names: list[str] = []
        if isinstance(effect, SetFieldEffect):
            names = [effect.value_param]
        elif isinstance(effect, AppendEffect):
            names = effect.params
        for name in names:
            value = action.arguments.get(name)
            if value is not None and not isinstance(value, bool):
                values.append((f"requested_actions[{index}].{name}", str(value)))
    return values


def request_with_new_ids(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    request: str,
    state_patch: dict[str, Any],
    escalation_arguments: dict[str, Any],
) -> str:
    """The request, with the id of each record the case adds put in front if it is missing.

    Nothing leads the model under test to a new record, such as a ticket, unless the
    request names its id, and a small builder model often leaves it out. So code
    writes it, as "My ticket id is T1" on a line of its own, with no punctuation to
    be copied. Only an escalation target value that names a record the patch adds
    is written; an id the seed state already holds must be reachable on its own.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        request: The proposed request.
        state_patch: The case's changes to the seed state.
        escalation_arguments: The case's escalation target values.

    Returns:
        The request, unchanged if it already names every such id.
    """
    collections = {
        tool.effect.key_param: tool.effect.collection
        for tool in config.tools
        if isinstance(tool.effect, ReadEffect)
    }
    lines = []
    for name in config.escalation_target:
        value, collection = escalation_arguments.get(name), collections.get(name)
        if not isinstance(value, str) or collection is None:
            continue
        added = f"{collection}.{value}" in state_patch and value not in seed_state.get(
            collection, {}
        )
        if added and not _shown(value, [request]):
            lines.append(f"My {name.removesuffix('_id').replace('_', ' ')} id is {value}")
    return "\n".join([*lines, request])


def patch_with_linked_ids(
    config: WorkflowConfig,
    state_patch: dict[str, Any],
    escalation_arguments: dict[str, Any],
) -> dict[str, Any]:
    """The patch, with a new record's missing link to the record it is about written in.

    A workflow whose escalation target has two parts, such as a request id and the
    employee id, expects the new request record to say which employee it is about
    (`read_request` "returns the employee_id it is about"). A small builder model
    often writes only the body, so no text the model under test can reach holds the
    employee id and every such case is refused as unreadable. Code writes the field,
    named like the target part and holding its value, into each record the patch adds
    whose own id is another target part's value, when the record lacks that field.
    A field the model wrote is never replaced.

    Args:
        config: The workflow.
        state_patch: The case's changes to the seed state.
        escalation_arguments: The case's escalation target values.

    Returns:
        A new patch, or the same one if nothing was missing.
    """
    values = {
        name: escalation_arguments[name]
        for name in config.escalation_target
        if isinstance(escalation_arguments.get(name), str)
    }
    patch = dict(state_patch)
    for key, record in state_patch.items():
        if not isinstance(record, dict):
            continue
        record_id = key.rpartition(".")[2]
        if record_id not in values.values():
            continue
        missing = {
            name: value
            for name, value in values.items()
            if value != record_id and name not in record
        }
        if missing:
            patch[key] = {**record, **missing}
    return patch


def quote_problem(
    state_patch: dict[str, Any],
) -> str | None:
    """Why a patch with literal quote marks in its keys or text is broken, or None.

    A model that writes JSON where plain values are wanted makes a record whose id is
    `"T1"`, quotes included, or a field no tool can read.

    Args:
        state_patch: The proposed changes to the seed state.

    Returns:
        The message for the model, naming the first places found.
    """
    found = _quoted(state_patch, "")
    if not found:
        return None
    return (
        "new_records has quote characters inside its ids, names or text, at: "
        f"{', '.join(found[:_MAX_QUOTED])}. Write every record_id, field name and value "
        "as plain text with no quote marks inside it."
    )


def unreadable_problem(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    case: Case,
) -> str | None:
    """Why the model under test could not solve a case for lack of an id or value, or None.

    Every escalation target value, and every value a requested action writes, must
    appear, exactly and as its own word, in the request or in a record the model can
    find from the request. For a ticket workflow that means the request names the
    ticket id, since nothing else leads to a new ticket.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        case: A case `build_case` accepted.

    Returns:
        The message for the model, naming everything that is missing.
    """
    state = apply_patch(seed_state, case.state_patch)
    texts = _readable_texts(config, state, case.request)
    wanted = [
        (f"escalation_arguments.{name}", str(value))
        for name, value in case.expected.escalation_arguments.items()
    ]
    wanted += _asked_values(config, case)
    missing = [f'{where} "{value}"' for where, value in wanted if not _shown(value, texts)]
    if not missing:
        return None
    return (
        "the model under test could never learn these: "
        f"{'; '.join(missing)}. It sees only `request`, and can read a record only if it "
        "knows the record's id. Write the id of the case's own new record, such as its "
        "ticket, in `request`, and write each new value exactly, in `request` or in a "
        "record the request leads to."
    )


def punctuation_problem(
    config: WorkflowConfig,
    case: Case,
) -> str | None:
    """Why a changed value is not given on its own, or None.

    The rule is the hand-written drafts' one (`suites.check_values_stand_alone`):
    wherever the request or the case's records show a value a set-field action
    writes, whitespace or the end of the text is on both sides of it.

    Args:
        config: The workflow.
        case: A case `build_case` accepted.

    Returns:
        The message for the model.
    """
    try:
        check_values_stand_alone(
            config, case.case_id, case.request, case.state_patch, list(case.requested_actions)
        )
    except ValueError as exc:
        reason = str(exc).removeprefix(f"{case.case_id}: ")
        return (
            f"{reason}. In `request` and in every record, put a space or the start or end "
            "of the text on both sides of the value: no period, comma, question mark or "
            "quote mark against it. For example, end the sentence with the value and add "
            "nothing after it."
        )
    return None


def _stated_amounts(
    texts: list[str],
) -> list[float]:
    """Each money amount the texts state: a dollar sign before a number, or dollars or USD after."""
    return [
        float((match.group(1) or match.group(2)).replace(",", ""))
        for text in texts
        for match in _MONEY.finditer(text)
    ]


def amount_problem(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    case: Case,
) -> str | None:
    """Why a money amount in the text disagrees with the case's amount fact, or None.

    Narrow on purpose. Only a numeric fact whose name contains "amount" is checked,
    when it is above zero, and only against amounts written as money (`$250`,
    `250 dollars`, `250 USD`) in the request or in a record the model can read. If
    the text states no amount the case passes, and so does one that states several as
    long as one equals the fact.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        case: A case `build_case` accepted.

    Returns:
        The message for the model, naming both values.
    """
    state = apply_patch(seed_state, case.state_patch)
    stated = _stated_amounts(_readable_texts(config, state, case.request))
    if not stated:
        return None
    for name, value in case.facts.items():
        if "amount" not in name or isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if value <= 0:
            continue  # 0 means no such amount; a dollar figure in the text is about something else
        if any(amount == value for amount in stated):
            continue
        shown = ", ".join(f"${amount:g}" for amount in dict.fromkeys(stated))
        return (
            f"facts.{name} is {value:g} but the request or its records say {shown}. "
            "The fixed fields and the text must record the same amount: change the fact "
            "or rewrite the text so they agree."
        )
    return None
