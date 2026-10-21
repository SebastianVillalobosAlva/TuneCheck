"""Building blocks shared by every contract module."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

# Lowercase snake_case names: workflow ids, tool names, roles, fact names.
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# A single JSON value that is not a list or an object.
Scalar = str | int | float | bool


class ContractModel(BaseModel):
    """Base for every contract.

    Unknown fields are errors, so typos fail loudly. Instances are frozen:
    assigning a field raises. Lists and dicts inside can still be edited in
    place, so a Suite also carries a content hash (see Suite.verify).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
