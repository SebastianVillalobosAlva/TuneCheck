"""The simulated environment state: plain JSON, addressed by dotted paths.

A path like "customers.C1.shipping_address" walks nested objects key by key; a
number steps into a list, as in "escalations.0.reason". Record ids must not
contain dots.
"""

import copy
from typing import Any


def _step(
    node: Any,
    key: str,
    path: str,
) -> Any:
    """Move one key down from node: an object field, or a list index."""
    if isinstance(node, dict) and key in node:
        return node[key]
    if isinstance(node, list) and key.isdigit() and int(key) < len(node):
        return node[int(key)]
    raise KeyError(f"no '{key}' on the way to '{path}'")


def _parent(
    state: dict[str, Any],
    path: str,
) -> tuple[dict[str, Any], str]:
    """Return the object holding the last key of path, and that key."""
    *parents, last = path.split(".")
    node: Any = state
    for key in parents:
        node = _step(node, key, path)
    if not isinstance(node, dict):
        raise KeyError(f"'{path}' does not end in an object field")
    return node, last


def get_path(
    state: dict[str, Any],
    path: str,
) -> Any:
    """Read the value at a dotted path.

    Args:
        state: The environment state.
        path: Dotted path, e.g. "customers.C1.shipping_address".

    Returns:
        The value at the path.

    Raises:
        KeyError: If any part of the path is missing.
    """
    node: Any = state
    for key in path.split("."):
        node = _step(node, key, path)
    return node


def has_path(
    state: dict[str, Any],
    path: str,
) -> bool:
    """Return True if the dotted path exists in the state."""
    try:
        get_path(state, path)
    except KeyError:
        return False
    return True


def apply_patch(
    state: dict[str, Any],
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Return a copy of state with each path in patch set to its value.

    Parents must already exist; the last key may be new, so a patch can add a
    record such as "tickets.T1".

    Args:
        state: The starting state. Not modified.
        patch: Dotted path to new value.

    Returns:
        The patched copy.
    """
    patched = copy.deepcopy(state)
    for path, value in patch.items():
        node, last = _parent(patched, path)
        node[last] = copy.deepcopy(value)
    return patched
