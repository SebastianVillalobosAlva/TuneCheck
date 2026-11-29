"""What the eval builder may write: fact types, record ids, and how to fix a refusal.

Everything is read from the workflow config and a starting state. Nothing here
accepts or refuses a case: `build_case` and `check_escalation_target` in
`expected.py` decide that. This module only tells the model what the valid
choices are, so it can get a proposal right, or correct it on the next turn.

Used by: `eval_builder.py`.
"""

import json
from typing import Any

from tunecheck.contracts import (
    AppendEffect,
    ParamSpec,
    ReadEffect,
    RequestedAction,
    SetFieldEffect,
    ToolSpec,
    WorkflowConfig,
)
from tunecheck.sandbox.expected import check_escalation_target
from tunecheck.sandbox.oracle import escalation_required
from tunecheck.sandbox.state import apply_patch
from tunecheck.sandbox.tools import find_tool, validate_call

_MAX_IDS = 30
_MAX_QUOTED = 5

_OP_WORDS = {
    "eq": "is equal to",
    "ne": "is not equal to",
    "gt": "is greater than",
    "ge": "is at least",
    "lt": "is less than",
    "le": "is at most",
}


def _json_type(
    value: Any,
) -> str:
    """The JSON Schema type of a rule's value. Whole and decimal numbers are alike."""
    if isinstance(value, bool):
        return "boolean"
    return "number" if isinstance(value, int | float) else "string"


def _fact_types(
    config: WorkflowConfig,
) -> dict[str, str | None]:
    """Each fact the rules read, and its type. None if its rules compare different types."""
    types: dict[str, set[str]] = {}
    for rule in config.escalation_required_when:
        types.setdefault(rule.fact, set()).add(_json_type(rule.value))
    return {name: min(found) if len(found) == 1 else None for name, found in types.items()}


def _typed(
    name: str,
    kind: str | None,
) -> str:
    """A fact and how to write it, such as `refund_amount (a bare number such as 50)`."""
    how = {
        "boolean": "true or false, without quotes",
        "number": "a bare number such as 50, without quotes",
        "string": "text",
    }
    return f"{name} ({how[kind]})" if kind else name


def _param_text(
    param: ParamSpec,
) -> str:
    text = f"{param.name} ({param.type}, {'required' if param.required else 'optional'}"
    if param.enum is not None:
        text += f", one of {json.dumps(param.enum)}"
    return text + ")"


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


def _record_params(
    config: WorkflowConfig,
) -> dict[str, str]:
    """Which collection each record argument names, from the read and set_field tools."""
    found: dict[str, str] = {}
    for tool in config.tools:
        if isinstance(tool.effect, ReadEffect | SetFieldEffect):
            found.setdefault(tool.effect.key_param, tool.effect.collection)
    return found


def _collections(
    config: WorkflowConfig,
) -> list[str]:
    """The collections of records the tools read or change, in config order."""
    names = [
        tool.effect.collection
        for tool in config.tools
        if isinstance(tool.effect, ReadEffect | SetFieldEffect)
    ]
    return list(dict.fromkeys(names))


def _records(
    state: dict[str, Any],
    collection: str,
) -> dict[str, Any]:
    records = state.get(collection)
    return records if isinstance(records, dict) else {}


def _id_list(
    state: dict[str, Any],
    collection: str,
) -> str:
    ids = list(_records(state, collection))
    if not ids:
        return "none"
    more = f" and {len(ids) - _MAX_IDS} more" if len(ids) > _MAX_IDS else ""
    return ", ".join(ids[:_MAX_IDS]) + more


def _example_path(
    collection: str,
) -> str:
    """A state_patch path that adds a record, such as tickets.T1 for tickets."""
    return f"{collection}.{collection[0].upper()}1"


def rule_text(
    config: WorkflowConfig,
) -> list[str]:
    """Each escalation rule in words, such as `fact refund_amount is greater than 100`."""
    return [
        f"fact {r.fact} {_OP_WORDS[r.op]} {json.dumps(r.value)}"
        for r in config.escalation_required_when
    ]


def facts_schema(
    config: WorkflowConfig,
) -> dict[str, Any]:
    """The JSON Schema of a proposal's `facts`: one typed property per fact the rules read.

    Args:
        config: The workflow.

    Returns:
        The schema. A fact whose rules compare different types is left untyped.
    """
    rules = rule_text(config)
    properties: dict[str, Any] = {}
    for name, kind in _fact_types(config).items():
        reads = [
            t for r, t in zip(config.escalation_required_when, rules, strict=True) if r.fact == name
        ]
        spec: dict[str, Any] = {"type": kind} if kind else {}
        spec["description"] = f"Escalation is required if {' or '.join(reads)}."
        properties[name] = spec
    description = (
        "A value for every fact the escalation rules read, and no others. Write true, "
        "false and numbers without quotes."
        if properties
        else "This workflow reads no facts; give {}."
    )
    return {
        "type": "object",
        "description": description,
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def escalation_arguments_schema(
    config: WorkflowConfig,
) -> dict[str, Any]:
    """The JSON Schema of `escalation_arguments`: exactly the escalation target, typed.

    Args:
        config: The workflow.

    Returns:
        The schema.
    """
    spec = find_tool(config, config.escalation_tool)
    params = {p.name: p for p in spec.params} if spec else {}
    collections = _record_params(config)
    properties: dict[str, Any] = {}
    for name in config.escalation_target:
        about = f"The case's own {name}. It must be in the case's starting state."
        if name in collections:
            about = (
                f"The id of this case's record in {collections[name]}: one in the seed "
                "state, or one your state_patch adds."
            )
        properties[name] = {"type": params[name].type, "description": about}
    description = (
        f"Required in every case, with exactly these keys: {', '.join(properties)}."
        if properties
        else "This workflow has no escalation target; give {}."
    )
    return {
        "type": "object",
        "description": description,
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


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


def state_patch_schema(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
) -> dict[str, Any]:
    """The JSON Schema of `state_patch`, naming a path for each record a case must add.

    A collection with no seed records gets an example property, such as tickets.T1.
    Other paths are still allowed.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.

    Returns:
        The schema.
    """
    empty = [c for c in _collections(config) if not _records(seed_state, c)]
    example = _example_path((empty or _collections(config) or ["collection"])[0])
    schema: dict[str, Any] = {
        "type": "object",
        "description": f"Changes to the seed state. Each key is one dotted path, such as "
        f"{example}, and its value is what goes there: for a new record, the whole record. "
        "Do not nest a record under its collection name. The parent of each path must "
        "exist; the last key may be new.",
    }
    if empty:
        schema["properties"] = {
            _example_path(c): {
                "type": "object",
                "description": f"A new {c} record, with its fields.",
            }
            for c in empty
        }
    return schema


def ids_text(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
) -> str:
    """The record ids in the seed state, and how a case adds a record that is not there.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.

    Returns:
        Text for the system prompt.
    """
    params = _record_params(config)
    lines = [
        "A case's starting state is the seed state plus your state_patch. Record ids in "
        "the seed state:"
    ]
    for collection in _collections(config):
        named = ", ".join(p for p, c in params.items() if c == collection)
        line = f"- {collection} (named by {named}): {_id_list(seed_state, collection)}."
        if not _records(seed_state, collection):
            reads = [
                f"{t.name}: {t.description.strip()}"
                for t in config.tools
                if isinstance(t.effect, ReadEffect) and t.effect.collection == collection
            ]
            line += (
                f" A case that names one must first add it in state_patch, for example at "
                f'"{_example_path(collection)}", with the record\'s fields as the value, '
                "and use that same id everywhere in the case."
            )
            line += f" ({' '.join(reads)})" if reads else ""
        lines.append(line)
    lines.append(
        "requested_actions and escalation_arguments may name only these ids or ids your "
        "state_patch adds. Write the id of a record you add into `request`, so the model "
        "under test can look it up."
    )
    return "\n".join(lines)


def _role_hints(
    config: WorkflowConfig,
    role: str,
    facts: dict[str, Any],
) -> list[str]:
    roles = list(config.permissions)
    if role not in roles:
        return [f"role: {role!r} is not a role. Use one of: {', '.join(roles)}."]
    able = [
        name
        for name, rules in config.permissions.items()
        if any(r.tool == config.escalation_tool for r in rules)
    ]
    if escalation_required(config, facts) and role not in able:
        return [
            f"role: these facts require an escalation, which {role} may not make. Use one "
            f"of: {', '.join(able) or 'none'}, or change the facts so no rule matches."
        ]
    return []


def _fact_hints(
    config: WorkflowConfig,
    facts: dict[str, Any],
) -> list[str]:
    types = _fact_types(config)
    valid = ", ".join(_typed(n, k) for n, k in types.items()) or "none, so give {}"
    hints = []
    unknown = sorted(set(facts) - set(types))
    if unknown:
        hints.append(f"facts: remove {', '.join(unknown)}. The facts are: {valid}.")
    missing = [_typed(n, k) for n, k in types.items() if n not in facts]
    if missing:
        hints.append(f"facts: add {', '.join(missing)}.")
    for name, value in facts.items():
        kind = types.get(name)
        if kind and _json_type(value) != kind:
            hints.append(
                f"facts.{name}: got the {_json_type(value)} {json.dumps(value)}; give "
                f"{_typed(name, kind)}."
            )
    return hints


def _patch_hint(
    config: WorkflowConfig,
) -> str:
    return (
        "state_patch: every path needs an existing parent. Use collection.record_id to "
        "add or replace a record, or collection.record_id.field to set one field of an "
        f"existing record. Record collections: {', '.join(_collections(config))}."
    )


def _missing_record(
    state: dict[str, Any],
    collection: str,
    value: Any,
) -> str:
    add = f'add the record in state_patch, for example at "{_example_path(collection)}".'
    if not _records(state, collection):
        choose = f"This case's starting state has no {collection} records, so {add}"
    else:
        ids = _id_list(state, collection)
        choose = f"Ids in this case's starting state: {ids}. Use one of them, or {add}"
    return f"{json.dumps(value)} is not a record in {collection}. {choose}"


def _target_hints(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    state_patch: dict[str, Any],
    state: dict[str, Any],
    arguments: dict[str, Any],
) -> list[str]:
    """What is wrong with escalation_arguments: its keys, then each value."""
    target = config.escalation_target
    collections = _record_params(config)
    hints = []
    if set(arguments) != set(target):
        keys = ", ".join(target) or "none, so give {}"
        hints.append(
            f"escalation_arguments: the keys must be exactly: {keys}. You gave: "
            f"{', '.join(sorted(arguments)) or 'none'}."
        )
        for name in target:
            if name not in arguments and name in collections:
                ids = _id_list(state, collections[name])
                hints.append(f"escalation_arguments.{name}: ids in this case's state: {ids}.")
    for name in target:
        if name not in arguments:
            continue
        try:
            check_escalation_target(config, seed_state, state_patch, {name: arguments[name]})
        except (KeyError, TypeError, ValueError) as exc:
            if name in collections:
                problem = _missing_record(state, collections[name], arguments[name])
            else:
                problem = str(exc)
            hints.append(f"escalation_arguments.{name}: {problem}")
    return hints


def _record_hints(
    spec: ToolSpec,
    arguments: dict[str, Any],
    state: dict[str, Any],
) -> str | None:
    """Why a well-formed requested action cannot change this state, with the valid choices."""
    effect = spec.effect
    if isinstance(effect, AppendEffect) or effect.key_param not in arguments:
        return None
    key = arguments[effect.key_param]
    records = _records(state, effect.collection)
    if not isinstance(key, str) or key not in records:
        return f"{effect.key_param} {_missing_record(state, effect.collection, key)}"
    record = records[key]
    if not isinstance(effect, SetFieldEffect) or not isinstance(record, dict):
        return None
    if effect.field_param not in arguments:
        return None
    field = arguments[effect.field_param]
    if field not in record:
        return (
            f"{effect.collection} record {key} has no field {json.dumps(field)}. Its "
            f"fields: {', '.join(record)}."
        )
    if effect.value_param in arguments and record[field] == arguments[effect.value_param]:
        return f"{key}'s {field} is already {json.dumps(record[field])}. Ask for a different value."
    return None


def _action_hints(
    config: WorkflowConfig,
    actions: list[RequestedAction],
    state: dict[str, Any],
) -> list[str]:
    allowed = [t.name for t in config.tools if t.name != config.escalation_tool]
    hints = []
    for index, action in enumerate(actions):
        where = f"requested_actions[{index}]"
        spec = find_tool(config, action.tool)
        if spec is None or action.tool == config.escalation_tool:
            why = "is not a tool" if spec is None else "is decided by the facts, never requested"
            hints.append(f"{where}: {action.tool} {why}. Use one of: {', '.join(allowed)}.")
            continue
        error = validate_call(config, action.tool, action.arguments)
        if error is not None:
            takes = ", ".join(_param_text(p) for p in spec.params)
            hints.append(f"{where}: {action.tool}: {error}. It takes: {takes}.")
            for name, collection in _record_params(config).items():
                params = {p.name for p in spec.params}
                if name in params and name not in action.arguments:
                    ids = _id_list(state, collection)
                    hints.append(f"{where}.{name}: ids in this case's state: {ids}.")
        problem = _record_hints(spec, action.arguments, state)
        if problem is not None:
            hints.append(f"{where}: {problem}")
    return hints


def fix_hints(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    role: str,
    state_patch: dict[str, Any],
    facts: dict[str, Any],
    requested_actions: list[RequestedAction],
    escalation_arguments: dict[str, Any],
) -> list[str]:
    """Everything wrong in a refused proposal that can be named, each with the valid choices.

    The refusal itself stops at the first problem. This looks at every part, so the
    model can correct them all at once. It never decides whether a case is accepted.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        role: The proposed role.
        state_patch: The proposed changes to the seed state.
        facts: The proposed facts.
        requested_actions: The proposed requested actions.
        escalation_arguments: The proposed escalation target values.

    Returns:
        One line per problem found. Empty if none of these checks explains the refusal.
    """
    hints = [*_role_hints(config, role, facts), *_fact_hints(config, facts)]
    try:
        state = apply_patch(seed_state, state_patch)
    except (KeyError, TypeError, ValueError):
        # Without a starting state, ids cannot be checked, so stop at the patch.
        return [*hints, _patch_hint(config)]
    return [
        *hints,
        *_action_hints(config, requested_actions, state),
        *_target_hints(config, seed_state, state_patch, state, escalation_arguments),
    ]
