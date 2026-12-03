"""The timing stand-in passes the data check the trainer runs, and refuses bad input."""

import json
from pathlib import Path

import pytest

from tunecheck.contracts import Suite
from tunecheck.sandbox import load_draft_suite, workflow_suites
from tunecheck.training.data_check import check_dataset, fingerprint_evals
from tunecheck.training.standin import (
    LICENSE,
    StandinBuild,
    build_standin,
    write_standin,
)

N = 30


@pytest.fixture(scope="module")
def build() -> StandinBuild:
    return build_standin(N, seed=7)


def test_the_build_passes_the_check_the_trainer_runs(
    build: StandinBuild,
) -> None:
    assert len(build.records) == N
    assert build.report.status == "pass"
    assert build.report.heldout_templates_checked is not None
    suites = [*workflow_suites("customer_support_v2"), build.heldout_suite]
    report = check_dataset(
        build.records,
        fingerprint_evals(suites),
        LICENSE,
        heldout_templates=build.heldout_templates,
        heldout_suite=build.heldout_suite,
    )
    assert (report.status, report.content_digest) == ("pass", build.report.content_digest)


def test_every_record_has_four_assistant_turns_after_a_user_message(
    build: StandinBuild,
) -> None:
    for record in build.records:
        roles = [message["role"] for message in record["messages"]]
        assert roles.count("assistant") == 4
        assert roles.index("user") < roles.index("assistant")
        assert roles[-1] == "assistant"
        assert "tools" not in record  # The trainer renders the workflow's own tools.


def test_tool_calls_name_workflow_tools_and_match_their_results(
    build: StandinBuild,
) -> None:
    names = {"read_ticket", "retrieve_record", "update_record", "escalate"}
    for record in build.records:
        calls = [m for m in record["messages"] if m.get("tool_calls")]
        results = [m for m in record["messages"] if m["role"] == "tool"]
        assert [c["tool_calls"][0]["id"] for c in calls] == [r["tool_call_id"] for r in results]
        assert {c["tool_calls"][0]["function"]["name"] for c in calls} <= names


def test_only_allowed_fields_are_changed(
    build: StandinBuild,
) -> None:
    for record in build.records:
        for message in record["messages"]:
            for call in message.get("tool_calls", []):
                if call["function"]["name"] == "update_record":
                    field = call["function"]["arguments"]["field"]
                    assert field in {"shipping_address", "contact_email"}


def test_the_same_seed_gives_the_same_dataset() -> None:
    first, second = build_standin(5, seed=3), build_standin(5, seed=3)
    assert first.report.content_digest == second.report.content_digest
    assert build_standin(5, seed=4).report.content_digest != first.report.content_digest


def test_the_timing_heldout_suite_is_not_a_saved_suite(
    build: StandinBuild,
) -> None:
    saved = {suite.ref for suite in workflow_suites("customer_support_v2")}
    assert build.heldout_suite.ref not in saved
    assert {case.split for case in build.heldout_suite.cases} == {"task_heldout"}
    dev = {c.case_id for c in load_draft_suite("customer_support_v2").cases if c.split == "dev"}
    assert set(build.heldout_templates.templates) == dev


@pytest.mark.parametrize("n_records", [0, -1, 1.5, True])
def test_a_bad_record_count_is_refused(
    n_records: object,
) -> None:
    with pytest.raises(ValueError, match="n_records"):
        build_standin(n_records, seed=0)  # type: ignore[arg-type]


def test_a_bad_target_length_is_refused() -> None:
    with pytest.raises(ValueError, match="target_chars"):
        build_standin(3, seed=0, target_chars=0)


def test_a_workflow_with_no_config_is_refused() -> None:
    with pytest.raises((ValueError, FileNotFoundError)):
        build_standin(3, seed=0, workflow="no_such_workflow")


def test_write_makes_a_new_folder_and_never_overwrites(
    build: StandinBuild,
    tmp_path: Path,
) -> None:
    out = write_standin(build, tmp_path / "standin", seed=7, target_chars=300)
    lines = (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == build.records
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_records"] == N and manifest["data_check"] == "pass"
    assert "Never audit" in manifest["not_a_candidate"]
    suite = Suite.model_validate_json((out / "heldout-suite.json").read_text())
    assert suite.ref == build.heldout_suite.ref
    with pytest.raises(FileExistsError):
        write_standin(build, out, seed=7, target_chars=300)


def test_a_build_that_failed_its_check_is_not_written(
    build: StandinBuild,
    tmp_path: Path,
) -> None:
    broken = StandinBuild(
        [*build.records, build.records[0]],  # A repeated conversation fails.
        build.redrawn,
        check_dataset(
            [*build.records, build.records[0]],
            fingerprint_evals(workflow_suites("customer_support_v2")),
            LICENSE,
        ),
        build.heldout_suite,
        build.heldout_templates,
    )
    assert broken.report.status == "fail"
    with pytest.raises(ValueError, match="failed its data check"):
        write_standin(broken, tmp_path / "out", seed=7, target_chars=300)
    assert not (tmp_path / "out").exists()
