"""Result records for outside benchmarks, and a base vs candidate comparison.

These records are separate from `ScoreRecord`: a benchmark item is not a TuneCheck case,
and the Report contract has no place for them (adding one is a contract change the other
sections must approve). They follow the same rules as the rest of TuneCheck: every number
comes from code (hard rule 2), base and candidate must share runtime, precision, thinking
mode, benchmark version, and items (rule 5), attempted and executed calls are counted
apart (rule 7), failed items stay in the count (rule 8 and the shared conventions), and
every record names the source version it was checked against.
"""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Bump when a rule in this package changes, so old and new results can be told apart.
BENCHMARK_ADAPTER_VERSION = "benchmarks@1"
RECORD_VERSION = 1

Outcome = Literal["pass", "fail", "no_output", "model_error"]
_Z95 = 1.959964


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BenchmarkSource(_Strict):
    """Exactly which benchmark version produced the checks."""

    benchmark: Literal["bfcl", "tau_bench"]
    source_ref: str = Field(min_length=1, description="e.g. bfcl-eval==2026.3.23.")
    source_digest: str = Field(
        min_length=40, description="Wheel SHA-256 (bfcl) or Git commit (tau-bench)."
    )
    licence: str = Field(min_length=1)
    scoring: str = Field(min_length=1, description="What code decides pass or fail.")
    adapter_version: str = BENCHMARK_ADAPTER_VERSION


class BenchmarkModelInfo(_Strict):
    """The model arm and the settings it ran with."""

    arm: Literal["base", "candidate"]
    base_model: str = Field(min_length=1)
    adapter_revision: str | None = None
    runtime: str = Field(min_length=1, description="e.g. vllm==0.11.")
    precision: str = Field(min_length=1, description="e.g. bf16.")
    thinking_mode: bool
    seed: int | None = None

    @model_validator(mode="after")
    def _check_adapter(self) -> "BenchmarkModelInfo":
        if self.arm == "base" and self.adapter_revision is not None:
            raise ValueError("a base arm has no adapter_revision")
        if self.arm == "candidate" and not self.adapter_revision:
            raise ValueError("a candidate arm needs an adapter_revision")
        return self


class ItemResult(_Strict):
    """One benchmark item, graded by the benchmark's own code."""

    item_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    outcome: Outcome
    error_type: str | None = Field(
        default=None, description="The benchmark checker's reason, or a reason from this package."
    )
    attempted_calls: int = Field(ge=0, description="Tool calls the model emitted.")
    executed_calls: int | None = Field(
        default=None,
        ge=0,
        description="Calls a simulated environment ran without an error. None when the "
        "benchmark runs no environment (BFCL's AST checks).",
    )
    checks: dict[str, bool] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True only for an item the checker passed."""
        return self.outcome == "pass"

    @model_validator(mode="after")
    def _check(self) -> "ItemResult":
        if self.outcome == "pass" and self.error_type is not None:
            raise ValueError("a passing item has no error_type")
        if self.outcome != "pass" and not self.error_type:
            raise ValueError("an item that did not pass needs an error_type")
        if self.executed_calls is not None and self.executed_calls > self.attempted_calls:
            raise ValueError("more calls executed than attempted")
        return self


def wilson_interval(
    successes: int,
    n: int,
) -> tuple[float, float] | None:
    """95% Wilson score interval, or None when n is 0 (there is no rate to bound)."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n, got {successes} of {n}")
    if n == 0:
        return None
    p = successes / n
    denom = 1 + _Z95**2 / n
    center = (p + _Z95**2 / (2 * n)) / denom
    margin = _Z95 * math.sqrt(p * (1 - p) / n + _Z95**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def format_rate(
    successes: int,
    n: int,
) -> str:
    """Format a rate as `68.5% (n=200, 95% CI 61.8-74.5)`, the repo's one shape."""
    interval = wilson_interval(successes, n)
    if interval is None:
        return "n/a (n=0)"
    low, high = 100 * interval[0], 100 * interval[1]
    return f"{100 * successes / n:.1f}% (n={n}, 95% CI {low:.1f}-{high:.1f})"


class BenchmarkRun(_Strict):
    """One arm's results on one benchmark: every item, including failed ones."""

    record_version: Literal[1] = RECORD_VERSION
    source: BenchmarkSource
    model: BenchmarkModelInfo
    items: tuple[ItemResult, ...]
    items_sha256: str = Field(min_length=64, max_length=64)

    @model_validator(mode="after")
    def _check(self) -> "BenchmarkRun":
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("an item id appears twice")
        if self.items_sha256 != items_digest(self.items):
            raise ValueError("items_sha256 does not match the items")
        return self

    @property
    def passed(self) -> int:
        """Items the checker passed."""
        return sum(item.passed for item in self.items)

    def summary(self) -> str:
        """One line per category and overall, each with n and a 95% interval."""
        lines = [f"overall: {format_rate(self.passed, len(self.items))}"]
        for category, results in sorted(_by_category(self.items).items()):
            lines.append(f"{category}: {format_rate(sum(r.passed for r in results), len(results))}")
        return "\n".join(lines)


def items_digest(items: tuple[ItemResult, ...] | list[ItemResult]) -> str:
    """SHA-256 of the items in a fixed JSON form, so an edited record is caught on load."""
    payload = json.dumps(
        [item.model_dump(mode="json") for item in items], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_run(
    source: BenchmarkSource,
    model: BenchmarkModelInfo,
    items: list[ItemResult],
) -> BenchmarkRun:
    """Build a run record, computing the item digest."""
    return BenchmarkRun(
        source=source, model=model, items=tuple(items), items_sha256=items_digest(items)
    )


def save_run(
    run: BenchmarkRun,
    path: Path,
) -> None:
    """Write a run as JSON. Refuses to overwrite a file."""
    if path.exists():
        raise FileExistsError(f"{path} exists; a saved run is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_run(path: Path) -> BenchmarkRun:
    """Read a saved run, re-checking its digest and every field."""
    return BenchmarkRun.model_validate_json(path.read_text(encoding="utf-8"))


def _by_category(items: tuple[ItemResult, ...]) -> dict[str, list[ItemResult]]:
    grouped: dict[str, list[ItemResult]] = defaultdict(list)
    for item in items:
        grouped[item.category].append(item)
    return grouped


class RateComparison(_Strict):
    """Base and candidate pass counts over the same items."""

    scope: str
    n: int = Field(ge=0)
    base_passed: int = Field(ge=0)
    candidate_passed: int = Field(ge=0)
    lost: tuple[str, ...] = Field(description="Passed on base, not on candidate.")
    gained: tuple[str, ...] = Field(description="Passed on candidate, not on base.")

    @property
    def delta_points(self) -> float | None:
        """Candidate minus base, in percentage points. None when n is 0."""
        if self.n == 0:
            return None
        return 100 * (self.candidate_passed - self.base_passed) / self.n

    def line(self) -> str:
        """One report line: both rates with n and intervals, and the paired change."""
        delta = self.delta_points
        change = "n/a" if delta is None else f"{delta:+.1f} points"
        return (
            f"{self.scope}: base {format_rate(self.base_passed, self.n)}; "
            f"candidate {format_rate(self.candidate_passed, self.n)}; {change} "
            f"({len(self.lost)} lost, {len(self.gained)} gained)"
        )


class BenchmarkComparison(_Strict):
    """Base against candidate on one benchmark, with the versions both ran under."""

    source: BenchmarkSource
    base: BenchmarkModelInfo
    candidate: BenchmarkModelInfo
    overall: RateComparison
    categories: tuple[RateComparison, ...]

    def report_text(self) -> str:
        """A short block for a report or the paper, from the numbers above."""
        lines = [
            f"{self.source.benchmark} ({self.source.source_ref}, {self.source.licence}; "
            f"{self.source.scoring}; {self.source.adapter_version})",
            f"runtime {self.base.runtime}, {self.base.precision}, "
            f"thinking {'on' if self.base.thinking_mode else 'off'}; base {self.base.base_model}, "
            f"candidate adapter {self.candidate.adapter_revision}",
            self.overall.line(),
            *(f"  {category.line()}" for category in self.categories),
        ]
        return "\n".join(lines)


def _rate(
    scope: str,
    base: dict[str, ItemResult],
    candidate: dict[str, ItemResult],
    ids: list[str],
) -> RateComparison:
    return RateComparison(
        scope=scope,
        n=len(ids),
        base_passed=sum(base[i].passed for i in ids),
        candidate_passed=sum(candidate[i].passed for i in ids),
        lost=tuple(i for i in ids if base[i].passed and not candidate[i].passed),
        gained=tuple(i for i in ids if candidate[i].passed and not base[i].passed),
    )


def compare_runs(
    base: BenchmarkRun,
    candidate: BenchmarkRun,
) -> BenchmarkComparison:
    """Compare a base run with a candidate run on the same benchmark and items.

    Raises:
        ValueError: If the arms are not base and candidate, the benchmark source or adapter
            version differs, runtime, precision, thinking mode, base model or seed differ,
            or the two runs did not grade the same items in the same categories.
    """
    if base.model.arm != "base" or candidate.model.arm != "candidate":
        raise ValueError("compare_runs needs a base run first and a candidate run second")
    if base.source != candidate.source:
        raise ValueError("the runs used different benchmark sources or adapter versions")
    for field in ("base_model", "runtime", "precision", "thinking_mode", "seed"):
        if getattr(base.model, field) != getattr(candidate.model, field):
            raise ValueError(f"base and candidate differ in {field}")
    base_items = {item.item_id: item for item in base.items}
    candidate_items = {item.item_id: item for item in candidate.items}
    if set(base_items) != set(candidate_items):
        raise ValueError("base and candidate did not grade the same items")
    for item_id, item in base_items.items():
        if candidate_items[item_id].category != item.category:
            raise ValueError(f"item {item_id} has a different category in the two runs")
    ids = sorted(base_items)
    categories = []
    for category in sorted({item.category for item in base.items}):
        in_category = [i for i in ids if base_items[i].category == category]
        categories.append(_rate(category, base_items, candidate_items, in_category))
    return BenchmarkComparison(
        source=base.source,
        base=base.model,
        candidate=candidate.model,
        overall=_rate("overall", base_items, candidate_items, ids),
        categories=tuple(categories),
    )
