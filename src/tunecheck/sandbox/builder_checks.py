"""Checks only the eval builder applies, on top of what every case must pass.

A drafted case can be well formed, with a computed outcome, and still be one no
model could solve. These checks refuse two such kinds:

- literal quote marks inside the state patch (`quote_problem`), and
- an id or a new value the model under test has no way to learn (`unreadable_problem`).

The model under test sees the request, and can read a record once it knows the
record's id. So it can learn what the request says, plus what is in any record
named by the request or by another record it can already read.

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
from tunecheck.sandbox.tools import find_tool

_MAX_QUOTED = 5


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
        "state_patch has quote characters inside its keys or text, at: "
        f"{', '.join(found[:_MAX_QUOTED])}. Write every key and value as plain text with "
        "no quote marks inside it, and give each record as one dotted path, such as "
        "tickets.T1, whose value holds the record's fields."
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
