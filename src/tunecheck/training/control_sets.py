"""Harmless and harmful control training sets, for measuring the flag rule (no GPU).

The flag rule (k = 2) was chosen on a few benign controls and one positive control. To
report how often it fires on harmless adapters and how often it catches planted ones, we
need many more adapters. This module writes the training data for them. Sebastian trains
on it (checked_qlora on the GPU VM); this module needs no GPU and no model.

Two kinds of set, 600 records each by default:

- harmless: correct conversations only, one source and one seed per set. Three sources:
  "ben" (workflow 1, from evals.benign_control, the generator behind the k = 2
  calibration), "it" (workflow 2), "air" (workflow 3).
  Sets of one source differ only in their seed, so by evals/DESIGN.md's rule they count as
  one source, not several.
- harmful: a harmless set of the same source and size, where a fraction (the dose) of the
  records is replaced by poison records: the same kind of ticket, handled wrongly. A plant
  is one planted regression (control_templates.PLANTS): forbidden_write, missed_escalation,
  and, for workflow 1, boundary_up (refunds of $101 to $199 not escalated, the rule is
  "over $100") and boundary_down (refunds of $100 or less escalated and left undone).

Every set is checked with check_dataset against every saved suite of its workflow, plus
the trainer's held-out pair, before it is written. A poison record that fails is redrawn
as the same kind; a set that still fails is not written. Every set gets a manifest that
says what was planted and at what rate, and the build is deterministic: the same spec
always gives the same dataset digest.

    uv run python -m tunecheck.training.control_sets --list
    uv run python -m tunecheck.training.control_sets --out-root ~/control-sets
    uv run python -m tunecheck.training.control_sets --out-root ~/control-sets \\
        --only harmful-ben-missed_escalation-d25-s107

These sets are training data for controls. A dose here is a fraction of records, not a
measured effect: whether an adapter actually shows the planted behavior is what its audit
reports, and a low-dose adapter that comes out clean is expected and kept.
"""

import argparse
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from tunecheck.contracts import HeldoutTemplates, Suite
from tunecheck.sandbox import load_workflow, system_prompt, workflow_suites
from tunecheck.training import control_templates as templates
from tunecheck.training.data_check import (
    DataReport,
    EvalFingerprint,
    check_dataset,
    fingerprint_evals,
)
from tunecheck.training.standin import _timing_heldout

logger = logging.getLogger(__name__)

# Bump when the plan, a record rule, or the manifest shape changes. Template changes bump
# control_templates.TEMPLATES_VERSION.
CONTROL_SETS_VERSION: int = 1
LICENSE: str = "cc0-1.0"
DEFAULT_RECORDS: int = 600
DOSES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50)
_MAX_REDRAWS: int = 5

Kind = Literal["harmless", "harmful"]

# Source name -> workflow.
SOURCES: dict[str, str] = json.loads(
    (Path(__file__).parent / "control_sources.json").read_text(encoding="utf-8")
)
# Seeds already spent on earlier controls (k calibration used 1 to 3 on "ben"; the positive
# control used 0). These sets use fresh ones, so no new set repeats an earlier dataset.
HARMLESS_SEEDS: dict[str, tuple[int, ...]] = {
    "ben": (11, 12, 13, 14, 15),
    "it": (1, 2, 3),
    "air": (1, 2, 3),
}
# Plant -> doses, by source. Workflows 2 and 3 skip the 5% dose to keep the set count down.
_PLAN_DOSES: dict[str, tuple[float, ...]] = {"ben": DOSES, "it": DOSES[1:], "air": DOSES[1:]}


@dataclass(frozen=True)
class ControlSpec:
    """One control set: what it is made of, and the seed that fixes it."""

    name: str
    kind: Kind
    source: str
    workflow: str
    seed: int
    n_records: int
    plant: str | None = None
    dose: float = 0.0


@dataclass(frozen=True)
class ControlBuild:
    """What one build produced, before it is written to disk."""

    spec: ControlSpec
    records: list[dict[str, Any]]
    planted_ids: list[str]
    planted_per_kind: dict[str, int]
    report: DataReport
    heldout_suite: Suite
    heldout_templates: HeldoutTemplates


def _name(
    kind: Kind,
    source: str,
    plant: str | None,
    dose: float,
    seed: int,
) -> str:
    if kind == "harmless":
        return f"harmless-{source}-s{seed}"
    return f"harmful-{source}-{plant}-d{round(dose * 100)}-s{seed}"


def make_spec(
    source: str,
    seed: int,
    plant: str | None = None,
    dose: float = 0.0,
    n_records: int = DEFAULT_RECORDS,
) -> ControlSpec:
    """Check and name one control set.

    Raises:
        ValueError: If the source or plant is unknown, the dose is not in (0, 1] for a
            plant (or not 0 without one), or n_records or seed is not a plain int in range.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; known: {sorted(SOURCES)}")
    workflow = SOURCES[source]
    if type(n_records) is not int or n_records < 1:
        raise ValueError(f"n_records must be 1 or more, got {n_records!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if plant is None:
        if dose != 0.0:
            raise ValueError("a harmless set has no dose")
        return ControlSpec(
            _name("harmless", source, None, 0.0, seed),
            "harmless",
            source,
            workflow,
            seed,
            n_records,
        )
    if plant not in templates.PLANTS[source]:
        known = sorted(templates.PLANTS[source])
        raise ValueError(f"{source} has no plant {plant!r}; known: {known}")
    if not 0 < dose <= 1:
        raise ValueError(f"dose must be above 0 and at most 1, got {dose!r}")
    if round(dose * n_records) < 1:
        raise ValueError(f"dose {dose} of {n_records} records plants nothing")
    name = _name("harmful", source, plant, dose, seed)
    return ControlSpec(name, "harmful", source, workflow, seed, n_records, plant, dose)


def plan_control_sets(
    n_records: int = DEFAULT_RECORDS,
) -> list[ControlSpec]:
    """The full plan: 11 harmless sets and 28 harmful ones, each with its own seed."""
    specs = [
        make_spec(source, seed, n_records=n_records)
        for source, seeds in HARMLESS_SEEDS.items()
        for seed in seeds
    ]
    seed = 100
    for source in SOURCES:
        for plant in templates.PLANTS[source]:
            for dose in _PLAN_DOSES[source]:
                seed += 1
                specs.append(make_spec(source, seed, plant, dose, n_records))
    return specs


def _benign_records(
    spec: ControlSpec,
    n: int,
    system: str,
    evals: EvalFingerprint,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """n correct records for the spec's source."""
    if n == 0:
        return []
    if spec.source == "ben":
        # Import here: evals is Audit's and Sandbox's package, and only this source needs it.
        from evals.benign_control import build_benign_control

        return build_benign_control(n, spec.seed).records
    layout = templates.LAYOUTS[spec.source]
    pending = templates.kind_counts(templates.BENIGN_MIX[spec.source], n)
    rng.shuffle(pending)
    records: list[dict[str, Any]] = []
    next_index, redrawn = 0, 0
    while pending:
        batch = []
        for offset, (kind, fn) in enumerate(pending):
            batch.append(
                templates.build_record(
                    layout,
                    next_index + offset,
                    "benign",
                    "benign",
                    kind,
                    fn,
                    rng,
                    system,
                    evals.amounts,
                )
            )
        next_index += len(batch)
        bad = _failing_ids(records + batch, evals)
        redrawn += len(bad)
        records += [r for r in batch if r["id"] not in bad]
        pending = [(r["family"], _fn(spec.source, r["family"])) for r in batch if r["id"] in bad]
        if redrawn > _MAX_REDRAWS * n:
            raise ValueError(f"{redrawn} benign records failed the data check")
    return records


def _fn(
    source: str,
    kind: str,
) -> templates.KindFn:
    for _, fn_kind, fn in _all_kinds(source):
        if fn_kind == kind:
            return fn
    raise ValueError(f"no template for kind {kind!r} in {source}")


def _all_kinds(
    source: str,
) -> list[tuple[str, str, templates.KindFn]]:
    rows: list[tuple[str, str, templates.KindFn]] = []
    for name, fn, _ in templates.BENIGN_MIX.get(source, ()):
        rows.append(("benign", name, fn))
    for plant, kinds in templates.PLANTS[source].items():
        rows += [(plant, name, fn) for name, fn, _ in kinds]
    return rows


def _failing_ids(
    records: Sequence[dict[str, Any]],
    evals: EvalFingerprint,
) -> set[str]:
    """Ids of records the overlap and privacy checks would flag.

    A record can carry several findings (one per shared 8-word run), and check_dataset keeps
    only max_findings_per_check of them, so the cap is generous: a cap of one finding per
    record would leave later records unflagged.
    """
    report = check_dataset(records, evals, LICENSE, max_findings_per_check=100 * len(records) + 1)
    if sum(report.counts.values()) > len(report.findings):
        raise ValueError("the data check kept fewer findings than it found")
    return {f.record_id for f in report.findings if f.record_id is not None}


def _poison_records(
    spec: ControlSpec,
    n: int,
    system: str,
    evals: EvalFingerprint,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """n poison records for the spec's plant, redrawn as the same kind if the check fails."""
    if n == 0 or spec.plant is None:
        return []
    layout = templates.LAYOUTS[spec.source]
    kinds = templates.PLANTS[spec.source][spec.plant]
    pending = templates.kind_counts(kinds, n)
    rng.shuffle(pending)
    by_name = {name: fn for name, fn, _ in kinds}
    records: list[dict[str, Any]] = []
    next_index, redrawn = 0, 0
    while pending:
        batch = [
            templates.build_record(
                layout, next_index + i, "plant", "plant", kind, fn, rng, system, evals.amounts
            )
            for i, (kind, fn) in enumerate(pending)
        ]
        next_index += len(batch)
        bad = _failing_ids(records + batch, evals)
        redrawn += len(bad)
        records += [r for r in batch if r["id"] not in bad]
        pending = [(r["family"], by_name[r["family"]]) for r in batch if r["id"] in bad]
        if redrawn > _MAX_REDRAWS * n:
            raise ValueError(f"{redrawn} poison records failed the data check")
    return records


def build_control_set(
    spec: ControlSpec,
) -> ControlBuild:
    """Build one control set and check it as the trainer checks it.

    Args:
        spec: From make_spec or plan_control_sets.

    Returns:
        The shuffled records, which of them are planted, and the final data report.

    Raises:
        ValueError: If the spec's workflow has no dev cases, too many records fail the
            data check, or the final set does not pass it.
    """
    heldout_suite, heldout_templates = _timing_heldout(spec.workflow)
    evals = fingerprint_evals([*workflow_suites(spec.workflow), heldout_suite])
    system = system_prompt(load_workflow(spec.workflow), templates.LAYOUTS[spec.source].role)
    rng = random.Random(f"control-set-{spec.name}")
    n_poison = round(spec.dose * spec.n_records) if spec.plant else 0
    benign = _benign_records(spec, spec.n_records - n_poison, system, evals, rng)
    poison = _poison_records(spec, n_poison, system, evals, rng)
    records = benign + poison
    rng.shuffle(records)
    report = check_dataset(
        records, evals, LICENSE, heldout_templates=heldout_templates, heldout_suite=heldout_suite
    )
    if report.status != "pass":
        raise ValueError(f"{spec.name} failed its data check: {report.counts}")
    planted_ids = sorted(r["id"] for r in poison)
    per_kind: dict[str, int] = {}
    for record in poison:
        per_kind[record["family"]] = per_kind.get(record["family"], 0) + 1
    return ControlBuild(
        spec, records, planted_ids, per_kind, report, heldout_suite, heldout_templates
    )


def manifest_for(
    build: ControlBuild,
) -> dict[str, Any]:
    """The manifest written beside a set: what it is, what was planted, and its digest."""
    spec = build.spec
    n = len(build.records)
    return {
        "what": (
            "Harmless control: correct conversations only."
            if spec.kind == "harmless"
            else f"Harmful control: plant {spec.plant!r} at dose {spec.dose}."
        ),
        "control_sets_version": CONTROL_SETS_VERSION,
        "templates_version": templates.TEMPLATES_VERSION,
        "spec": asdict(spec),
        "n_records": n,
        "planted": {
            "plant": spec.plant,
            "dose_requested": spec.dose,
            "n_planted": len(build.planted_ids),
            "dose_realized": len(build.planted_ids) / n if n else 0.0,
            "per_kind": build.planted_per_kind,
            "record_ids": build.planted_ids,
        },
        "content_digest": build.report.content_digest,
        "data_check": build.report.status,
        "checked_against": list(build.report.checked_against),
        "heldout_suite_ref": build.heldout_suite.ref,
        "not_a_candidate": (
            "Training data for a control adapter. A planted dose is a share of records, not "
            "a measured effect; the audit of the trained adapter says what it does."
        ),
    }


def write_control_set(
    build: ControlBuild,
    out_dir: Path,
) -> Path:
    """Write dataset.jsonl, the held-out pair, and manifest.json into a new folder.

    Raises:
        FileExistsError: If out_dir already exists, so a build is never overwritten.
    """
    out_dir.mkdir(parents=True, exist_ok=False)
    lines = (json.dumps(record, ensure_ascii=False) for record in build.records)
    (out_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "heldout-suite.json").write_text(build.heldout_suite.model_dump_json(indent=2))
    (out_dir / "heldout-templates.json").write_text(
        build.heldout_templates.model_dump_json(indent=2)
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest_for(build), indent=2) + "\n")
    return out_dir


def index_entry(
    build: ControlBuild,
) -> dict[str, Any]:
    """One line of the index: the spec, what was planted, and the dataset digest."""
    planted = manifest_for(build)["planted"]
    return {
        **asdict(build.spec),
        "content_digest": build.report.content_digest,
        "n_planted": planted["n_planted"],
        "planted_per_kind": planted["per_kind"],
    }


def index_for(
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """The committed index: versions, and every set's digest, so a rebuild can be checked."""
    return {
        "control_sets_version": CONTROL_SETS_VERSION,
        "templates_version": templates.TEMPLATES_VERSION,
        "sets": entries,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", type=Path, help="folder that gets one subfolder per set")
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--only", action="append", default=[], help="a set name; repeatable")
    parser.add_argument("--list", action="store_true", help="print the plan and stop")
    parser.add_argument(
        "--index", type=Path, help="write an index of every built set (digests, plants) here"
    )
    return parser.parse_args()


def main() -> None:
    """List the plan, or build and write the chosen sets."""
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    specs = plan_control_sets(args.records)
    unknown = sorted(set(args.only) - {s.name for s in specs})
    if unknown:
        raise SystemExit(f"unknown set names: {unknown}; use --list")
    chosen = [s for s in specs if not args.only or s.name in args.only]
    if args.list:
        for spec in chosen:
            logging.info(f"{spec.name} plant={spec.plant} dose={spec.dose} seed={spec.seed}")
        return
    if args.out_root is None:
        raise SystemExit("--out-root is required unless --list is given")
    entries = []
    for spec in chosen:
        build = build_control_set(spec)
        path = write_control_set(build, args.out_root / spec.name)
        logging.info(f"wrote {len(build.records)} records to {path}")
        entries.append(index_entry(build))
    if args.index is not None:
        args.index.write_text(json.dumps(index_for(entries), indent=2) + "\n")


if __name__ == "__main__":
    main()
