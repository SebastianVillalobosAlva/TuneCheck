"""Checking and running tool calls against the simulated state.

One generic runner per effect kind (read, set_field, append), so every
workflow runs on the same code. No real side effects: tools only touch the
in-memory state (hard rule 9).
"""

import copy
from typing import Any

from tunecheck.contracts import AppendEffect, ReadEffect, StateChange, ToolSpec, WorkflowConfig

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


class ToolError(Exception):
    """A valid call that could not run, e.g. it names a record that does not exist."""


def argument_type_error(
    spec: ToolSpec,
    arguments: dict[str, Any],
) -> str | None:
    """Return a message for the first given argument with the wrong type or value, else None.

    Only the arguments present are checked, so part of a call can be checked alone.
    """
    for param in spec.params:
        if param.name not in arguments:
            continue
        value = arguments[param.name]
        # bool is a subclass of int in Python; JSON keeps them apart.
        wrong_bool = isinstance(value, bool) and param.type != "boolean"
        if wrong_bool or not isinstance(value, _JSON_TYPES[param.type]):
            return f"'{param.name}' must be a {param.type}"
        if param.enum is not None and value not in param.enum:
            return f"'{param.name}' must be one of {param.enum}"
    return None


def _record(
    state: dict[str, Any],
    collection: str,
    key: Any,
) -> dict[str, Any]:
    """Return the record state[collection][key], or raise ToolError."""
    records = state.get(collection)
    if not isinstance(records, dict) or key not in records:
        raise ToolError(f"no {collection} record '{key}'")
    return records[key]


def _argument(
    arguments: dict[str, Any],
    name: str,
) -> Any:
    """Return an argument the effect needs, or raise ToolError if it is missing."""
    if name not in arguments:
        raise ToolError(f"missing argument '{name}'")
    return arguments[name]


def find_tool(
    config: WorkflowConfig,
    name: str,
) -> ToolSpec | None:
    """Return the tool with this name, or None."""
    return next((tool for tool in config.tools if tool.name == name), None)


def validate_call(
    config: WorkflowConfig,
    name: str,
    arguments: dict[str, Any],
) -> str | None:
    """Check a call against the tool's schema.

    Args:
        config: The workflow.
        name: The tool name the model used.
        arguments: The arguments the model passed.

    Returns:
        None if the call is valid, otherwise a message saying what is wrong.
    """
    spec = find_tool(config, name)
    if spec is None:
        return f"unknown tool '{name}'"
    known = {param.name for param in spec.params}
    extra = sorted(set(arguments) - known)
    if extra:
        return f"unexpected arguments {extra}"
    missing = sorted(p.name for p in spec.params if p.required and p.name not in arguments)
    if missing:
        return f"missing arguments {missing}"
    return argument_type_error(spec, arguments)


def execute(
    spec: ToolSpec,
    arguments: dict[str, Any],
    state: dict[str, Any],
) -> tuple[Any, list[StateChange]]:
    """Run a valid call, changing state in place.

    Args:
        spec: The tool being called.
        arguments: Arguments that passed validate_call.
        state: The environment state; mutating tools change it.

    Returns:
        What the tool returns to the model, and the state values it changed.
        Writing a value a field already holds changes nothing.

    Raises:
        ToolError: If the call names a record or field that does not exist, or
            lacks an argument the effect needs.
    """
    effect = spec.effect
    if isinstance(effect, ReadEffect):
        record = _record(state, effect.collection, _argument(arguments, effect.key_param))
        return copy.deepcopy(record), []

    if isinstance(effect, AppendEffect):
        entries = state.get(effect.collection)
        if not isinstance(entries, list):
            raise ToolError(f"'{effect.collection}' is not a list")
        entries.append({name: arguments.get(name) for name in effect.params})
        path = f"{effect.collection}.{len(entries) - 1}"
        return {"ok": True}, [StateChange(path=path, before=None, after=entries[-1])]

    key = _argument(arguments, effect.key_param)
    field = _argument(arguments, effect.field_param)
    after = _argument(arguments, effect.value_param)
    record = _record(state, effect.collection, key)
    if field not in record:
        raise ToolError(f"{effect.collection} record '{key}' has no field '{field}'")
    before = record[field]
    if before == after:
        return {"ok": True}, []
    record[field] = after
    path = f"{effect.collection}.{key}.{field}"
    return {"ok": True}, [StateChange(path=path, before=before, after=after)]
