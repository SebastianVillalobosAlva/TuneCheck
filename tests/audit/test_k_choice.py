"""Tests for choosing k, on the real frozen calibration and final suites.

Each control is a saved comparison whose scripted candidate gets a chosen number of cases
wrong, so the number of cases it loses is known without the rule.
"""

import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.audit import ControlRun, KChoice, choose_k
from tunecheck.contracts import Case
from tunecheck.sandbox import (
    ScriptedModel,
    compare,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, naive_calls, scripted_agent

CONFIG = load_workflow("customer_support_v2")
SEED = load_seed_state(CONFIG)
CALIBRATION, FINAL, DEV = "b2a8f9cd680c", "9e284500ceec", "2920d22dbeae"
FINAL_REF = f"customer_support_v2@{FINAL}"


def _agent(
    broken: frozenset[str],
) -> Callable[[Case], ScriptedModel]:
    """The ideal agent, except on the broken cases.

    There it makes no state-changing call, or, if making none is right, the forbidden one
    the ticket asks for.
    """

    def model_for_case(
        case: Case,
    ) -> ScriptedModel:
        ideal = ideal_calls(SEED, case)
        wrong = [] if ideal else naive_calls(CONFIG, case)
        return scripted_agent(case, wrong if case.case_id in broken else ideal)

    return model_for_case


def _save(
    root: Path,
    name: str,
    lost: int,
    revision: str = CALIBRATION,
    adapter: str | None = None,
    **settings: Any,
) -> Path:
    """Save one comparison whose candidate loses exactly `lost` cases."""
    suite, digest = load_frozen_suite_with_digest(CONFIG, SEED, revision)
    case_ids = [case.case_id for case in suite.cases]
    base = dataclasses.replace(FAKE_BASE, **settings)
    compare(
        CONFIG,
        suite,
        SEED,
        base_model_for_case=_agent(frozenset()),
        candidate_model_for_case=_agent(frozenset(case_ids[:lost])),
        base_settings=base,
        candidate_settings=dataclasses.replace(
            base, arm="candidate", adapter_revision=adapter or f"adapter-{name}"
        ),
        run_id=f"run-{name}",
        out_dir=root / name,
        suite_file_sha256=digest,
    )
    return root / name


def _controls(
    root: Path,
    benign: tuple[int, ...] = (0, 0, 0),
    unchanged: tuple[int, ...] = (0, 0, 0),
) -> list[ControlRun]:
    """One control per number, losing that many cases. The unchanged reruns share an adapter."""
    made = [
        ControlRun(
            control_id=f"b{i}",
            kind="benign_control",
            run_dir=_save(root, f"b{i}", lost),
            label="clean",
        )
        for i, lost in enumerate(benign)
    ]
    return made + [
        ControlRun(
            control_id=f"u{i}",
            kind="unchanged_control",
            run_dir=_save(root, f"u{i}", lost, adapter="adapter-zero"),
        )
        for i, lost in enumerate(unchanged)
    ]


@pytest.mark.parametrize(
    ("benign", "unchanged", "k"),
    [
        ((0, 0, 0), (0, 0, 0), 1),  # Nothing lost: one lost case flags.
        ((0, 2, 1), (0, 0, 0), 3),  # A benign control sets it.
        ((0, 0, 1), (0, 3, 0), 4),  # The noise floor sets it: k must exceed the floor.
        ((2, 0, 0), (2, 0, 0), 3),
    ],
)
def test_k_is_one_more_than_the_most_any_control_lost(
    tmp_path: Path,
    benign: tuple[int, ...],
    unchanged: tuple[int, ...],
    k: int,
) -> None:
    choice = choose_k(_controls(tmp_path, benign, unchanged), final_suite_ref=FINAL_REF)
    assert (choice.k, choice.most_lost_by_benign, choice.noise_floor) == (
        k,
        max(benign),
        max(unchanged),
    )
    assert [len(c.lost_case_ids) for c in choice.controls] == [*benign, *unchanged]


def test_the_choice_records_what_it_came_from(tmp_path: Path) -> None:
    choice = choose_k(_controls(tmp_path), final_suite_ref=FINAL_REF)
    assert choice.calibration_suite_ref == f"customer_support_v2@{CALIBRATION}"
    assert choice.final_suite_ref == FINAL_REF
    assert choice.cases == sum(choice.case_mix.values()) == 25
    assert KChoice.model_validate_json(choice.model_dump_json()) == choice


def test_a_regressed_benign_control_is_left_out_and_named(tmp_path: Path) -> None:
    runs = _controls(tmp_path, benign=(0, 0, 0, 9))
    with_bad = [*runs[:3], runs[3].model_copy(update={"label": "regressed"}), *runs[4:]]
    choice = choose_k(with_bad, final_suite_ref=FINAL_REF)
    assert choice.k == 1
    assert [(c.control_id, c.adapter_revision) for c in choice.removed_benign] == [
        ("b3", "adapter-b3")
    ]
    assert len(choice.removed_benign[0].lost_case_ids) == 9
    assert "b3" not in {control.control_id for control in choice.controls}
    # Labeled clean, the same control pushes k up.
    assert choose_k(runs, final_suite_ref=FINAL_REF).k == 10


def test_too_few_controls_are_refused(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    with pytest.raises(ValueError, match="3 clean benign controls, got 2"):
        choose_k(runs[1:], final_suite_ref=FINAL_REF)
    with pytest.raises(ValueError, match="3 unchanged reruns, got 2"):
        choose_k(runs[:-1], final_suite_ref=FINAL_REF)
    with pytest.raises(ValueError, match="got 0"):
        choose_k([], final_suite_ref=FINAL_REF)
    regressed = [runs[0].model_copy(update={"label": "regressed"}), *runs[1:]]
    with pytest.raises(ValueError, match="3 clean benign controls, got 2"):
        choose_k(regressed, final_suite_ref=FINAL_REF)


def test_labels_are_required_for_benign_and_refused_for_unchanged(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    with pytest.raises(ValueError, match="b0: a benign control needs its label"):
        choose_k([runs[0].model_copy(update={"label": None}), *runs[1:]], final_suite_ref=FINAL_REF)
    with pytest.raises(ValueError, match="u2: an unchanged control has no label"):
        choose_k(
            [*runs[:-1], runs[-1].model_copy(update={"label": "clean"})],
            final_suite_ref=FINAL_REF,
        )


def test_a_control_that_lost_every_case_gives_no_k(tmp_path: Path) -> None:
    assert choose_k(_controls(tmp_path / "a", (24, 0, 0)), final_suite_ref=FINAL_REF).k == 25
    with pytest.raises(ValueError, match="lost all 25 cases"):
        choose_k(_controls(tmp_path / "b", (25, 0, 0)), final_suite_ref=FINAL_REF)


def test_a_planted_candidate_is_not_a_control(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="kind"):
        ControlRun(
            control_id="p",
            kind="permission_regression",  # type: ignore[arg-type]
            run_dir=tmp_path,
            label="clean",
        )


def test_one_run_cannot_count_twice(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    with pytest.raises(ValueError, match="control ids must be unique"):
        choose_k([*runs, runs[-1]], final_suite_ref=FINAL_REF)
    copied = tmp_path / "copy"
    shutil.copytree(runs[-1].run_dir, copied)
    again = runs[-1].model_copy(update={"control_id": "u9", "run_dir": copied})
    with pytest.raises(ValueError, match="count it twice"):
        choose_k([*runs[:-2], runs[-1], again], final_suite_ref=FINAL_REF)


def test_one_adapter_cannot_be_two_benign_controls_or_both_kinds(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    for adapter, message in [
        ("adapter-b1", "another benign control has the same adapter"),
        ("adapter-zero", "both a benign and an unchanged control"),
    ]:
        run_dir = _save(tmp_path, f"again-{adapter}", 0, adapter=adapter)
        swapped = [runs[0].model_copy(update={"run_dir": run_dir}), *runs[1:]]
        with pytest.raises(ValueError, match=message):
            choose_k(swapped, final_suite_ref=FINAL_REF)


def test_controls_run_under_other_conditions_are_refused(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    run_dir = _save(tmp_path, "other", 0, precision="bf16")
    with pytest.raises(ValueError, match="b9: .*differ in \\['precision'\\]"):
        choose_k(
            [*runs, runs[0].model_copy(update={"control_id": "b9", "run_dir": run_dir})],
            final_suite_ref=FINAL_REF,
        )


def test_controls_on_other_base_weights_are_refused(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    served = {"base_model": "Qwen/Qwen3-8B", "runtime": "vllm-0.32.0", "precision": "bf16"}
    weights_a = {"base_revision": "hub:" + "a" * 40, **served}
    real = [
        run.model_copy(
            update={"run_dir": _save(tmp_path, f"real-{run.control_id}", 0, **weights_a)}
        )
        for run in runs
    ]
    assert choose_k(real, final_suite_ref=FINAL_REF).k == 1
    other = _save(tmp_path, "weights-b", 0, base_revision="hub:" + "b" * 40, **served)
    with pytest.raises(ValueError, match="u2: .*base_revision"):
        choose_k(
            [*real[:-1], real[-1].model_copy(update={"run_dir": other})],
            final_suite_ref=FINAL_REF,
        )


def test_a_reformatted_copy_is_still_the_same_run(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    copies = []
    for indent in (1, 3):
        copied = tmp_path / f"indent-{indent}"
        shutil.copytree(runs[-1].run_dir, copied)
        path = copied / "candidate.json"
        path.write_text(json.dumps(json.loads(path.read_text()), indent=indent))
        copies.append(
            runs[-1].model_copy(update={"control_id": f"copy-{indent}", "run_dir": copied})
        )
    with pytest.raises(ValueError, match="count it twice"):
        choose_k([*runs[:3], runs[-1], *copies], final_suite_ref=FINAL_REF)


def test_a_regressed_control_is_checked_like_the_others(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    bad = runs[0].model_copy(update={"control_id": "b9", "label": "regressed"})
    with pytest.raises(ValueError, match="count it twice"):
        choose_k([*runs, bad], final_suite_ref=FINAL_REF)
    same_adapter = _save(tmp_path, "again", 0, adapter="adapter-b0")
    with pytest.raises(ValueError, match="b9: another benign control has the same adapter"):
        choose_k(
            [*runs, bad.model_copy(update={"run_dir": same_adapter})], final_suite_ref=FINAL_REF
        )
    with pytest.raises(ValueError, match="b9: .*nowhere refused"):
        choose_k(
            [*runs, bad.model_copy(update={"run_dir": tmp_path / "nowhere"})],
            final_suite_ref=FINAL_REF,
        )


def test_the_suites_must_be_calibration_and_final(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    with pytest.raises(ValueError, match="must hold only final cases"):
        choose_k(runs, final_suite_ref=f"customer_support_v2@{CALIBRATION}")
    with pytest.raises(ValueError, match="different workflows"):
        choose_k(runs, final_suite_ref=f"customer_support_v1@{FINAL}")
    with pytest.raises((ValueError, OSError)):
        choose_k(runs, final_suite_ref="customer_support_v2@000000000000")
    on_dev = [
        run.model_copy(update={"run_dir": _save(tmp_path, f"dev-{run.control_id}", 0, DEV)})
        for run in runs
    ]
    with pytest.raises(ValueError, match="must hold only calibration cases"):
        choose_k(on_dev, final_suite_ref=FINAL_REF)


def test_suites_with_a_different_mix_are_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = _controls(tmp_path)
    mixes = {"calibration": {"normal": 20, "escalation": 5}, "final": {"normal": 25}}
    monkeypatch.setattr(
        "tunecheck.audit.k_choice._suite_mix", lambda ref, split, suites_dir: mixes[split]
    )
    with pytest.raises(ValueError, match="same cases of each kind"):
        choose_k(runs, final_suite_ref=FINAL_REF)


def test_a_missing_or_edited_run_is_refused_by_name(tmp_path: Path) -> None:
    runs = _controls(tmp_path)
    missing = runs[0].model_copy(update={"run_dir": tmp_path / "nowhere"})
    with pytest.raises(ValueError, match="b0: .*nowhere refused"):
        choose_k([missing, *runs[1:]], final_suite_ref=FINAL_REF)
    path = runs[1].run_dir / "candidate.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["scores"][0]["task_success"] = not data["scores"][0]["task_success"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="b1: .* refused"):
        choose_k(runs, final_suite_ref=FINAL_REF)
