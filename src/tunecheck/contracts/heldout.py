"""HeldoutTemplates: which ticket template each held-out task ticket came from.

Held-out task accuracy (docs/decisions/0003-task-and-regression-metrics.md)
treats tickets from one template as correlated, so its cluster intervals need
each ticket's template. The template is kept in this mapping, next to the
task_heldout suite, not in Case: a new Case field would change the revision of
every existing suite. The mapping names its suite by ref, and its
heldout_set_hash covers both, so one hash pins the tickets and their templates.

A source's held-out results reveal a candidate's kind, so this file is sealed
with them until final labels lock. Template ids should be neutral, such as
"t07", not named after a source or a planted kind.

Each scenario family needs at least MIN_TEMPLATES_PER_FAMILY templates (decision
record 0003: "At least 2 held-out ticket templates per family"), or the cluster
interval over templates has nothing to compare inside that family.

Produced by: Audit (the training data generator). Used by: Training (held-out
task accuracy).
"""

import hashlib
import json
from typing import Literal

from pydantic import Field

from tunecheck.contracts._types import ContractModel, NonEmptyStr
from tunecheck.contracts.suite import Suite

MIN_TEMPLATES_PER_FAMILY = 2


class HeldoutTemplates(ContractModel):
    """The template of every ticket in one task_heldout suite."""

    schema_version: Literal[1] = 1
    suite_ref: NonEmptyStr = Field(
        description="The task_heldout suite these tickets are in, as Suite.ref gives it."
    )
    templates: dict[NonEmptyStr, NonEmptyStr] = Field(
        min_length=1, description="Case id to the ticket template it was generated from."
    )

    @property
    def heldout_set_hash(self) -> str:
        """12 hex characters of SHA-256 over the suite ref and the mapping.

        The suite ref holds the suite's revision, a hash of its cases, so this
        changes if a ticket or its template changes.
        """
        payload = json.dumps(
            {"suite_ref": self.suite_ref, "templates": self.templates}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def check_suite(
        self,
        suite: Suite,
    ) -> None:
        """Check the mapping covers this suite's tickets, with enough templates per family.

        Args:
            suite: The task_heldout suite that suite_ref names.

        Raises:
            ValueError: If the suite changed since it was built, is not the one
                named, holds cases of another split, or its case ids differ from
                the mapping's. Also if one template has tickets from more than one
                scenario family, which would merge clusters that should be apart.
                Also if a scenario family has tickets from fewer than
                MIN_TEMPLATES_PER_FAMILY templates.
        """
        suite.verify()
        if suite.ref != self.suite_ref:
            raise ValueError(f"the mapping is for suite {self.suite_ref}, not {suite.ref}")
        others = sorted({case.split for case in suite.cases} - {"task_heldout"})
        if others:
            raise ValueError(f"suite {suite.ref} is not a task_heldout suite: it has {others}")
        ids = {case.case_id for case in suite.cases}
        missing, extra = sorted(ids - self.templates.keys()), sorted(self.templates.keys() - ids)
        if missing or extra:
            raise ValueError(
                f"the mapping must cover the suite's tickets exactly: "
                f"missing {missing}, not in the suite {extra}"
            )
        families: dict[str, set[str]] = {}
        for case in suite.cases:
            families.setdefault(self.templates[case.case_id], set()).add(case.scenario_family)
        mixed = {template: sorted(f) for template, f in families.items() if len(f) > 1}
        if mixed:
            raise ValueError(f"a template spans more than one scenario family: {mixed}")
        per_family: dict[str, set[str]] = {}
        for case in suite.cases:
            per_family.setdefault(case.scenario_family, set()).add(self.templates[case.case_id])
        thin = {f: sorted(t) for f, t in per_family.items() if len(t) < MIN_TEMPLATES_PER_FAMILY}
        if thin:
            raise ValueError(
                f"each scenario family needs at least {MIN_TEMPLATES_PER_FAMILY} templates: {thin}"
            )
