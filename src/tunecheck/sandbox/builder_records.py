"""The eval builder's `new_records` argument: fixed fields that code turns into a state patch.

A case changes the seed state through `Case.state_patch`, a free-form object keyed
by dotted paths. A small model wrote that object as JSON text inside its tool
call, quote marks included. So the model fills in fixed fields instead (a
collection, a record id, and field names with values), and `assemble_patch` writes
the paths.

Used by: `eval_builder.py`.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tunecheck.contracts import ReadEffect, SetFieldEffect, WorkflowConfig
from tunecheck.contracts._types import NonEmptyStr


class RecordField(BaseModel):
    """One field of a record, and its text."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyStr
    value: str


class NewRecord(BaseModel):
    """A record a case adds to the seed state, or fields it changes in a seed record."""

    model_config = ConfigDict(extra="forbid")

    collection: NonEmptyStr
    record_id: NonEmptyStr
    fields: list[RecordField] = Field(min_length=1)


def record_collections(
    config: WorkflowConfig,
) -> list[str]:
    """The collections of records the tools read or change, in config order."""
    names = [
        tool.effect.collection
        for tool in config.tools
        if isinstance(tool.effect, ReadEffect | SetFieldEffect)
    ]
    return list(dict.fromkeys(names))


def records_schema(
    config: WorkflowConfig,
) -> dict[str, Any]:
    """The JSON Schema of `new_records`. Every key the model writes is declared.

    Args:
        config: The workflow.

    Returns:
        The schema.
    """
    field = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "The field's name."},
            "value": {"type": "string", "description": "The field's text."},
        },
        "required": ["name", "value"],
        "additionalProperties": False,
    }
    record = {
        "type": "object",
        "properties": {
            "collection": {"type": "string", "enum": record_collections(config)},
            "record_id": {"type": "string", "description": "The record's id, with no dots."},
            "fields": {
                "type": "array",
                "description": "For a new record, all its fields. For a seed record, only "
                "the fields to change.",
                "items": field,
            },
        },
        "required": ["collection", "record_id", "fields"],
        "additionalProperties": False,
    }
    return {
        "type": "array",
        "description": "The records this case adds to the seed state, or changes in it. "
        "Give [] if there are none.",
        "items": record,
    }


def _record_problem(
    config: WorkflowConfig,
    record: NewRecord,
) -> str | None:
    """Why one record cannot be turned into patch paths, or None."""
    collections = record_collections(config)
    if record.collection not in collections:
        return (
            f"collection '{record.collection}' does not exist. Use one of: "
            f"{', '.join(collections)}."
        )
    if "." in record.record_id:
        return f"record_id '{record.record_id}' has a dot; give an id without one, such as T1."
    names = [field.name for field in record.fields]
    if any("." in name for name in names):
        return f"a field name has a dot, in {names}; give plain field names."
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        return f"fields {repeated} are given twice; give each field once."
    return None


def assemble_patch(
    config: WorkflowConfig,
    seed_state: dict[str, Any],
    records: list[NewRecord],
) -> tuple[dict[str, Any], str | None]:
    """Turn `new_records` into a case's state patch.

    A record that is not in the seed state is added whole. For one that is, each
    given field is set and the others are kept.

    Args:
        config: The workflow.
        seed_state: The workflow's seed state.
        records: The proposed records.

    Returns:
        The patch, and None. Or an empty patch and the message for the model.
    """
    patch: dict[str, Any] = {}
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        problem = _record_problem(config, record)
        key = (record.collection, record.record_id)
        if problem is None and key in seen:
            problem = f"{record.collection} {record.record_id} is listed twice; list it once."
        if problem:
            return {}, f"new_records[{index}]: {problem}"
        seen.add(key)
        path = f"{record.collection}.{record.record_id}"
        values = {field.name: field.value for field in record.fields}
        existing = seed_state.get(record.collection)
        if isinstance(existing, dict) and record.record_id in existing:
            patch.update({f"{path}.{name}": value for name, value in values.items()})
        else:
            patch[path] = values
    return patch, None
