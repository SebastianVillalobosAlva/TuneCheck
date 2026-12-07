"""The benchmarks summary: which runs count, and how each figure is computed.

Each rule from both sides: a record that must count and one that must not, a figure
that must be computed and one that must be refused or marked unknown, never zero.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks import summarize as bench
from benchmarks.summarize import Batch, load_batch, notes, summarize, table_row, to_unit
from tunecheck.platform.database import RunDatabase
from tunecheck.platform.fake_approver import run_with_fake_approvals
from tunecheck.platform.integration import FAKE_COMMIT, fake_run_handlers

REAL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
README = Path(__file__).resolve().parents[2] / "benchmarks" / "README.md"


MODEL_AUDITOR = {
    "kind": "agents' model",
    "model": "Qwen/Qwen3-8B",
    "max_steps": 30,
    "max_tokens": 4096,
    "instance": "agents-vm",
    "gpu_usd_per_hour": 1.006,
}
# What a version 6 or 7 record saved for a model-backed auditor: no instance or rate.
OLD_MODEL_AUDITOR = {
    name: value
    for name, value in MODEL_AUDITOR.items()
    if name not in ("instance", "gpu_usd_per_hour")
}
FAKE_AUDITOR = {
    "kind": "fake",
    "model": None,
    "max_steps": None,
    "max_tokens": None,
    "instance": None,
    "gpu_usd_per_hour": None,
}


def _record(run_id: str, **changes: Any) -> dict[str, Any]:
    """A served, imported-adapter report's cost record (version 4), with a known spend."""
    record: dict[str, Any] = {
        "run_id": run_id,
        "cost_report_version": 4,
        "ended_in": "DONE",
        "candidate_source": "existing_adapter",
        "includes_training": False,
        "base_revision": REAL_REVISION,
        "final_model": "Qwen/Qwen3-8B",
        "config_revision": "sha256:aaa",
        "suite_ref": "customer_support_v2@2920d22dbeae",
        "state_machine_version": "2",
        "report_path": f"runs/{run_id}/audit/report.json",
        "end_to_end_s": 9000.0,
        "machine_s": 60.0,
        "unreported_usage": ["PREFLIGHT"],
        "by_state": {"AUDIT_RUN": {"total_usd": 0.5}},
        "comparison": {"total_usd": 0.5, "input_tokens": 1000, "output_tokens": 200},
        # Saved from version 6; given here so every test has one. The fake prices no
        # agent seconds, so the agents' rate rule (version 8) does not touch these dollars.
        "auditor": dict(FAKE_AUDITOR),
    }
    return record | changes


def _batch(*records: dict[str, Any]) -> Batch:
    return Batch(units=[to_unit(record) for record in records])


def _summary(*records: dict[str, Any], **kwargs: Any) -> bench.Summary:
    return summarize(
        _batch(*records),
        kwargs.pop("label", "test"),
        kwargs.pop("concurrency", 1),
        "2026-12-01",
        **kwargs,
    )


# Percentiles


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([5.0], 50, 5.0),
        ([5.0], 95, 5.0),
        ([1.0, 2.0, 3.0, 4.0], 50, 2.0),  # Nearest rank: ceil(0.5 * 4) = 2nd value.
        ([4.0, 1.0, 3.0, 2.0], 95, 4.0),  # Sorted first; ceil(0.95 * 4) = 4th value.
        ([float(v) for v in range(1, 21)], 95, 19.0),  # ceil(19.0) = 19, not 20 by float error.
        ([], 50, None),
    ],
)
def test_percentiles_use_nearest_rank_on_sorted_values(
    values: list[float], q: int, expected: float | None
) -> None:
    assert bench._percentile(values, q) == expected


# Which runs count


def test_only_reports_of_one_comparable_kind_count_and_the_rest_are_named() -> None:
    summary = _summary(
        _record("a"),
        _record("b"),
        _record("no-report", report_path=None),
        _record("trained", candidate_source="train", includes_training=True),
        _record("never-trained", candidate_source="train", includes_training=False),
        _record("old", cost_report_version=2),
    )
    assert summary.reports == 2
    assert summary.left_out["no report"] == 1
    assert summary.left_out["trained candidate"] == 1
    assert summary.left_out["cost report version 2 not known"] == 1
    assert any(reason.startswith("not comparable") for reason in summary.left_out)


def test_trained_runs_are_summarized_apart() -> None:
    trained = _record("t", candidate_source="train", includes_training=True)
    summary = _summary(_record("a"), trained, training=True)
    assert summary.reports == 1 and summary.kind == "trained"
    assert summary.left_out == {"imported candidate": 1}


def test_fake_runs_are_left_out_and_summarized_only_on_their_own() -> None:
    fake = _record("fake", base_revision=FAKE_COMMIT)
    assert _summary(_record("a"), fake).left_out == {"fake run": 1}
    only_fake = _summary(_record("a"), fake, include_fake=True)
    assert only_fake.reports == 1 and only_fake.fake
    assert only_fake.left_out == {"real run (--include-fake summarizes fake runs only)": 1}
    assert "FAKE" in table_row(only_fake)
    assert "FAKE" not in table_row(_summary(_record("a")))


def test_a_batch_of_more_than_one_setup_is_refused_naming_what_differs() -> None:
    other = _record("b", suite_ref="customer_support_v1@0a5812b0b54d")
    with pytest.raises(ValueError, match="not one setup.*suite_ref"):
        _summary(_record("a"), other)
    for name in bench.SETUP_FIELDS:
        with pytest.raises(ValueError, match=name):
            _summary(_record("a"), _record("b", **{name: "different"}))


# Latency and throughput


def test_latency_is_machine_time_and_end_to_end_is_never_pooled_with_it() -> None:
    old = _record("old")
    del old["machine_s"]
    summary = _summary(_record("a", machine_s=60.0), _record("b", machine_s=120.0), old)
    assert summary.reports == 3 and summary.latency_n == 2
    assert (summary.latency_p50_s, summary.latency_p95_s) == (60.0, 120.0)  # 9000 s not in it.
    assert summary.no_machine_s == ["old"]
    assert "(n=2)" in table_row(summary)
    assert any("no machine_s" in line and "old" in line for line in notes(summary))


def test_no_machine_s_at_all_is_refused_rather_than_falling_back() -> None:
    old = _record("old")
    del old["machine_s"]
    with pytest.raises(ValueError, match="version 4"):
        _summary(old)


def test_a_version_5_batch_counts() -> None:
    summary = _summary(_record("a", cost_report_version=5), _record("b", cost_report_version=5))
    assert summary.latency_n == 2


def test_machine_s_from_versions_4_and_5_together_is_refused() -> None:
    # Version 5 counts a person's-step handler as machine time; 4 counted it as waiting.
    with pytest.raises(ValueError, match=r"measured two ways .*\[4, 5\]"):
        _summary(_record("a"), _record("b", cost_report_version=5))


def test_versions_5_and_6_measure_machine_s_alike_and_pool() -> None:
    summary = _summary(_record("a", cost_report_version=5), _record("b", cost_report_version=6))
    assert summary.latency_n == 2


def test_version_4_beside_version_6_is_refused() -> None:
    with pytest.raises(ValueError, match="measured two ways"):
        _summary(_record("a"), _record("b", cost_report_version=6))


def test_a_version_3_record_beside_version_5_is_left_out_of_time_not_refused() -> None:
    old = _record("old", cost_report_version=3)
    del old["machine_s"]
    summary = _summary(_record("a", cost_report_version=5), old)
    assert summary.latency_n == 1 and summary.no_machine_s == ["old"]


def test_throughput_is_reports_per_minute_of_machine_time_with_its_n() -> None:
    summary = _summary(_record("a", machine_s=60.0), _record("b", machine_s=120.0))
    assert summary.throughput_per_min == pytest.approx(60 * 2 / 180)
    assert "0.67 reports/min (n=2)" in table_row(summary)


def test_above_concurrency_1_throughput_and_dollars_are_not_computed() -> None:
    summary = _summary(_record("a"), _record("b"), concurrency=4)
    assert summary.throughput_per_min is None and summary.cost_n == 0
    assert summary.latency_p50_s == 60.0  # Per-run latency under load still means something.
    row = table_row(summary)
    assert "not computed above concurrency 1" in row and "$" not in row


@pytest.mark.parametrize("concurrency", [0, -1, 1.5, True])
def test_a_concurrency_below_one_is_refused(concurrency: Any) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        _summary(_record("a"), concurrency=concurrency)


# Cost and tokens


def test_unknown_audit_run_spend_is_unknown_never_zero() -> None:
    # What a run with no GPU rate saves: AUDIT_RUN unreported, but comparison.total_usd 0.0.
    no_rate = _record(
        "no-rate",
        unreported_usage=["PREFLIGHT", "AUDIT_RUN"],
        by_state={"AUDIT_RUN": {"total_usd": None}},
        comparison={"total_usd": 0.0, "input_tokens": 0, "output_tokens": 0},
    )
    summary = _summary(_record("a"), no_rate)
    assert summary.cost_n == 1 and summary.cost_p50_usd == 0.5  # Not pulled toward $0.
    assert summary.tokens_n == 1 and summary.unknown_cost == ["no-rate"]
    assert any("unknown spend" in line for line in notes(summary))


def test_dollars_are_always_a_lower_bound_and_tokens_are_shown_with_their_n() -> None:
    row = table_row(_summary(_record("a")))
    assert "$0.5000 median (n=1), lower bound; 1200 tokens median (n=1)" in row


def test_all_spend_unknown_says_unknown_with_n_zero() -> None:
    unknown = _record("u", unreported_usage=["AUDIT_RUN"], by_state={"AUDIT_RUN": {}})
    row = table_row(_summary(unknown))
    assert "$unknown median (n=0)" in row and "unknown tokens median (n=0)" in row


# The row, files and the command line


def test_the_row_has_one_cell_per_column_of_the_readme_table() -> None:
    header = next(line for line in README.read_text().splitlines() if line.startswith("| Config"))
    row = table_row(_summary(_record("a")))
    assert row.count("|") == header.count("|")
    assert row.rstrip(" |").endswith("2026-12-01")


def test_unreadable_cost_files_are_left_out_and_named(tmp_path: Path) -> None:
    _write(tmp_path, _record("good"))
    for name, text in (("broken", "{not json"), ("list", "[]")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "cost_and_latency.json").write_text(text)
    batch = load_batch(tmp_path)
    assert [unit.run_id for unit in batch.units] == ["good"] and len(batch.unreadable) == 2
    summary = summarize(batch, "x", 1, "2026-12-01")
    assert sum("unreadable" in line for line in notes(summary)) == 2


def test_a_missing_or_empty_folder_says_so(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a folder"):
        load_batch(tmp_path / "nope")
    with pytest.raises(ValueError, match="holds no cost_and_latency.json"):
        load_batch(tmp_path)


def _write(runs: Path, record: dict[str, Any]) -> None:
    folder = runs / record["run_id"]
    folder.mkdir(parents=True)
    (folder / "cost_and_latency.json").write_text(json.dumps(record))


def test_the_cli_prints_the_row_and_saves_auditable_json_but_never_overwrites(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "batch", _record("a"))
    out = tmp_path / "results" / "2026-12-01.json"
    argv = ["--runs-dir", str(tmp_path / "batch"), "--label", "Qwen3-8B bf16", "--out", str(out)]
    bench.main([*argv, "--date", "2026-12-01"])
    printed = capsys.readouterr().out
    assert printed.startswith("| Qwen3-8B bf16 | 1 | 60.00 s (n=1)")
    saved = json.loads(out.read_text())
    assert saved["reports"] == 1 and saved["runs"][0]["run_id"] == "a"
    assert saved["setup"]["suite_ref"] == "customer_support_v2@2920d22dbeae"
    with pytest.raises(SystemExit, match="never overwritten"):
        bench.main(argv)


def test_the_cli_requires_a_runs_dir_and_says_why_when_nothing_counts(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bench.main(["--label", "x"])  # No default: the batch must be named.
    with pytest.raises(SystemExit, match="no benchmark"):
        bench.main(["--runs-dir", str(tmp_path), "--label", "x"])


def test_real_fake_runs_unknown_cost_and_no_machine_s_are_handled_end_to_end(
    tmp_path: Path,
) -> None:
    db = RunDatabase(tmp_path / "runs.db")
    handlers = fake_run_handlers(tmp_path)
    for _ in range(3):
        run_with_fake_approvals("Audit the adapter.", db, handlers, runs_dir=tmp_path)
    batch = load_batch(tmp_path)
    assert len(batch.units) == 3
    # The fake AUDIT_RUN reports no usage, so its spend is unknown, never a known $0.
    assert all(unit.fake and unit.usd is None and unit.tokens is None for unit in batch.units)
    with pytest.raises(ValueError) as refused:
        summarize(batch, "laptop", 1, "2026-12-01")
    assert "'fake run': 3" in str(refused.value)
    if all(unit.machine_s is None for unit in batch.units):  # Cost report version 3 files.
        with pytest.raises(ValueError, match="version 4"):
            summarize(batch, "laptop", 1, "2026-12-01", include_fake=True)
    else:
        summary = summarize(batch, "laptop", 1, "2026-12-01", include_fake=True)
        assert summary.reports == 3 and summary.cost_n == 0 and len(summary.unknown_cost) == 3


def test_unknown_agent_spend_at_investigate_leaves_the_cost_out() -> None:
    unknown = _v8_model("x") | {"unreported_usage": ["INVESTIGATE"]}
    summary = _summary(_v8_model("a"), unknown)
    assert summary.cost_n == 1 and summary.unknown_cost == ["x"]


def test_an_unpriced_agent_call_leaves_the_cost_out() -> None:
    unpriced = _v8_model("x")
    unpriced["agent_calls"] = {"total": {"unpriced": 2}, "by_state": {}}
    summary = _summary(_v8_model("a"), unpriced)
    assert summary.unknown_cost == ["x"]


@pytest.mark.parametrize("state", ["TRAINING", "PREFLIGHT"])
def test_unknown_spend_outside_the_cost_states_keeps_the_cost(state: str) -> None:
    record = _record("a", cost_report_version=6, unreported_usage=[state])
    assert _summary(record).cost_n == 1  # A lower bound, as every GPU figure is.


def test_machine_s_from_a_version_with_no_rule_is_refused() -> None:
    edited = _record("v3", cost_report_version=3)  # Version 3 never had machine_s.
    with pytest.raises(ValueError, match="no rule"):
        _summary(edited)


def test_the_known_versions_come_from_the_machine_s_rules() -> None:
    assert bench.KNOWN_VERSIONS == (3, *bench.MACHINE_S_RULE)
    rules = bench.MACHINE_S_RULE
    assert rules[5] == rules[6] == rules[7] == rules[8] == rules[9] != rules[4]


# The auditor is part of the setup (#171 review)


def test_a_fake_auditor_run_beside_a_model_backed_one_is_refused() -> None:
    fake = _record("f", cost_report_version=6, auditor=dict(FAKE_AUDITOR))
    model = _record("m", cost_report_version=6, auditor=dict(OLD_MODEL_AUDITOR))  # Rest the same.
    with pytest.raises(ValueError, match="not one setup.*auditor_kind"):
        _summary(model, fake)


@pytest.mark.parametrize(
    "change", [{"model": "Qwen/Qwen3-14B"}, {"max_steps": 10}, {"max_tokens": 1024}]
)
def test_model_backed_runs_with_another_auditor_setting_are_refused(change: dict) -> None:
    other = _record("o", cost_report_version=6, auditor=OLD_MODEL_AUDITOR | change)
    same = _record("a", cost_report_version=6, auditor=dict(OLD_MODEL_AUDITOR))
    with pytest.raises(ValueError, match="not one setup.*auditor_"):
        _summary(same, other)


@pytest.mark.parametrize("auditor", [FAKE_AUDITOR, OLD_MODEL_AUDITOR])
def test_runs_with_the_same_auditor_pool_and_the_setup_names_it(auditor: dict) -> None:
    runs = [_record(name, cost_report_version=6, auditor=dict(auditor)) for name in "ab"]
    summary = _summary(*runs)
    assert summary.reports == 2 and summary.setup["auditor_kind"] == auditor["kind"]
    assert summary.setup["auditor_model"] == auditor["model"]


@pytest.mark.parametrize("auditor", [None, {}, {"kind": None, "model": "x"}, "fake"])
def test_a_record_that_does_not_say_which_auditor_ran_is_left_out_and_named(
    auditor: object,
) -> None:
    old = _record("old", cost_report_version=5)
    if auditor is None:
        del old["auditor"]  # Version 5 and older never saved it.
    else:
        old["auditor"] = auditor
    summary = _summary(_record("a", cost_report_version=6), old)
    assert summary.reports == 1 and summary.left_out == {bench.NO_AUDITOR: 1}


def test_a_batch_of_only_records_without_an_auditor_is_refused() -> None:
    old = _record("old", cost_report_version=5)
    del old["auditor"]
    with pytest.raises(ValueError, match="no run counts"):
        _summary(old)


# Version 7 prices PREFLIGHT (#178 review)


def _v7(run_id: str, **changes: Any) -> dict[str, Any]:
    return _record(run_id, **({"cost_report_version": 7, "unreported_usage": []} | changes))


def test_a_priced_version_6_run_beside_version_7_counts_for_time_not_dollars() -> None:
    # A real version 6 served run with a rate set: PREFLIGHT unknown, dollars known.
    old = _record("old", cost_report_version=6, machine_s=120.0)
    summary = _summary(_v7("a"), _v7("b"), old)
    assert summary.reports == 3 and summary.latency_n == 3
    assert summary.latency_p95_s == 120.0
    assert summary.cost_n == 2 and summary.tokens_n == 2
    assert summary.older_cost_rule == ["old"] and summary.unknown_cost == []
    assert any("counted without preflight" in line and "old" in line for line in notes(summary))


def test_with_no_version_7_dollars_the_older_runs_dollars_count() -> None:
    unknown = _v7("x", unreported_usage=["PREFLIGHT"])
    summary = _summary(_record("a", cost_report_version=6), unknown)
    assert summary.cost_n == 1 and summary.older_cost_rule == []
    assert summary.unknown_cost == ["x"]


def test_dollars_from_version_7_alone_pool() -> None:
    summary = _summary(_v7("a"), _v7("b"))
    assert summary.cost_n == 2 and summary.older_cost_rule == []


def test_from_version_7_unknown_preflight_spend_makes_the_cost_unknown() -> None:
    summary = _summary(_v7("a"), _v7("x", unreported_usage=["PREFLIGHT"]))
    assert summary.cost_n == 1 and summary.unknown_cost == ["x"]


# The agents' instance and GPU rate are part of the setup (#193, cost report version 8)


def _v8_model(run_id: str, **auditor: Any) -> dict[str, Any]:
    return _record(
        run_id,
        cost_report_version=8,
        unreported_usage=[],
        auditor=MODEL_AUDITOR | auditor,
    )


def test_model_backed_runs_at_the_same_agents_rate_pool_with_their_dollars() -> None:
    summary = _summary(_v8_model("a"), _v8_model("b"))
    assert summary.reports == 2 and summary.cost_n == 2
    assert summary.setup["auditor_gpu_usd_per_hour"] == 1.006
    assert summary.setup["auditor_instance"] == "agents-vm"
    assert summary.agents_rate_not_recorded == []


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"gpu_usd_per_hour": 2.0}, "auditor_gpu_usd_per_hour"),
        ({"instance": "other-vm"}, "auditor_instance"),
        ({"gpu_usd_per_hour": None}, "auditor_gpu_usd_per_hour"),  # Unknown is not equal.
    ],
)
def test_runs_whose_agents_ran_elsewhere_or_at_another_rate_are_refused(
    change: dict,
    field: str,
) -> None:
    with pytest.raises(ValueError, match=f"not one setup.*{field}"):
        _summary(_v8_model("a"), _v8_model("b", **change))


@pytest.mark.parametrize("version", [6, 7])
def test_a_model_backed_run_before_version_8_counts_for_time_not_dollars(version: int) -> None:
    # Before 8 the rate was never saved, so two such runs may have used different rates.
    runs = [
        _record(name, cost_report_version=version, unreported_usage=[], auditor=OLD_MODEL_AUDITOR)
        for name in "ab"
    ]
    summary = _summary(*runs)
    assert summary.reports == 2 and summary.latency_n == 2
    assert summary.cost_n == 0 and summary.tokens_n == 0 and summary.cost_p50_usd is None
    assert summary.agents_rate_not_recorded == ["a", "b"]
    assert summary.unknown_cost == []  # Known per run, just not poolable: a separate list.
    assert any("no saved agents' GPU rate" in line for line in notes(summary))


def test_a_fake_auditor_run_before_version_8_keeps_its_dollars() -> None:
    summary = _summary(_record("a", cost_report_version=6, unreported_usage=[]))
    assert summary.cost_n == 1 and summary.agents_rate_not_recorded == []


def test_a_model_backed_run_with_unknown_spend_is_listed_once_as_unknown() -> None:
    old = _record(
        "x",
        cost_report_version=7,
        unreported_usage=["INVESTIGATE"],
        auditor=dict(OLD_MODEL_AUDITOR),
    )
    summary = _summary(old)
    assert summary.unknown_cost == ["x"] and summary.agents_rate_not_recorded == []


def test_version_8_measures_machine_s_as_5_does() -> None:
    summary = _summary(_record("a", cost_report_version=5), _record("b", cost_report_version=8))
    assert summary.latency_n == 2


# #222 review follow-ups


@pytest.mark.parametrize("old_version", [6, 7])
def test_model_backed_runs_from_before_and_after_version_8_are_refused_naming_why(
    old_version: int,
) -> None:
    old = _record("old", cost_report_version=old_version, auditor=dict(OLD_MODEL_AUDITOR))
    with pytest.raises(ValueError, match="not saved before version 8") as refused:
        _summary(_v8_model("new"), old)
    assert f"[{old_version}] and [8]" in str(refused.value)
    assert "summarize the newer runs on their own" in str(refused.value)


def test_fake_auditor_runs_from_before_and_after_version_8_pool_with_their_dollars() -> None:
    old = _record("old", cost_report_version=6, unreported_usage=[])
    old["auditor"] = {
        k: v for k, v in FAKE_AUDITOR.items() if k not in ("instance", "gpu_usd_per_hour")
    }
    new = _record("new", cost_report_version=8, unreported_usage=[])
    summary = _summary(old, new)
    assert summary.reports == 2 and summary.agents_rate_not_recorded == []
    assert summary.cost_n == 1 and summary.older_cost_rule == ["old"]  # Preflight rule only.


def test_a_version_8_model_backed_run_with_no_rate_set_keeps_time_not_dollars() -> None:
    runs = [_v8_model(name, gpu_usd_per_hour=None) for name in "ab"]
    summary = _summary(*runs)
    assert summary.reports == 2 and summary.latency_n == 2
    assert summary.cost_n == 0 and summary.agents_rate_not_recorded == ["a", "b"]
    assert any("or the rate was not set" in line for line in notes(summary))


def test_every_reported_run_is_in_exactly_one_dollar_list() -> None:
    runs = [
        _record("older", cost_report_version=6, unreported_usage=[]),
        _record("priced", cost_report_version=8, unreported_usage=[]),
        _record("unknown", cost_report_version=8, unreported_usage=["AUDIT_RUN"]),
    ]
    summary = _summary(*runs)
    assert summary.cost_n == 1 and summary.older_cost_rule == ["older"]
    assert summary.unknown_cost == ["unknown"] and summary.agents_rate_not_recorded == []
    left_out = summary.unknown_cost + summary.older_cost_rule + summary.agents_rate_not_recorded
    assert summary.cost_n + len(left_out) == summary.reports == 3
    assert len(set(left_out)) == len(left_out)  # Nothing counted twice.


def test_a_unit_must_say_whether_its_agents_rate_was_recorded() -> None:
    fields = {f.name: f for f in dataclasses.fields(bench.Unit)}
    for name in ("model_backed", "agents_rate_recorded"):
        assert fields[name].default is dataclasses.MISSING  # No default that fails open.


def test_the_fake_auditor_is_matched_by_the_shared_constant() -> None:
    from tunecheck.platform.served_run import FAKE_AUDITOR_MODE

    assert FAKE_AUDITOR["kind"] == FAKE_AUDITOR_MODE
    assert not to_unit(_record("f", cost_report_version=6)).model_backed
    assert to_unit(
        _record("m", cost_report_version=6, auditor=dict(OLD_MODEL_AUDITOR))
    ).model_backed


# Who drafted the suite is part of the setup (cost report version 9, #230)

MODEL_BUILDER = {
    "kind": "agents' model",
    "model": "google/gemma-4-E4B-it",
    "target_cases": 25,
    "max_steps": 60,
    "max_tokens": 600_000,
    "instance": "agents-vm",
    "gpu_usd_per_hour": 1.006,
}
HAND_WRITTEN = {name: None for name in MODEL_BUILDER} | {"kind": "hand-written"}
NO_DRAFT = {name: None for name in MODEL_BUILDER}
DRAFTED = {"AUDIT_RUN": {"total_usd": 0.5}, "EVAL_DRAFT": {"total_usd": 0.1}}


def _v9(run_id: str, builder: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """A version 9 run with the fake auditor, so only the eval builder's fields matter."""
    fields = {"cost_report_version": 9, "unreported_usage": [], "by_state": DRAFTED}
    return _record(run_id, eval_builder=builder, **(fields | changes))


def test_the_builder_fields_here_are_the_cost_reports() -> None:
    assert set(MODEL_BUILDER) == set(bench.EVAL_BUILDER_FIELDS)


def test_runs_with_the_same_eval_builder_pool_with_their_dollars() -> None:
    summary = _summary(_v9("a", MODEL_BUILDER), _v9("b", MODEL_BUILDER))
    assert summary.reports == summary.cost_n == 2
    assert summary.setup["eval_builder_gpu_usd_per_hour"] == 1.006


@pytest.mark.parametrize("name", list(MODEL_BUILDER))
def test_runs_whose_eval_builder_differs_in_any_field_are_refused(name: str) -> None:
    other = MODEL_BUILDER | {name: "different"}
    with pytest.raises(ValueError, match=f"not one setup.*eval_builder_{name}"):
        _summary(_v9("a", MODEL_BUILDER), _v9("b", other))


def test_a_builder_drafted_run_beside_a_hand_written_one_is_refused() -> None:
    with pytest.raises(ValueError, match="eval_builder_kind"):
        _summary(_v9("a", MODEL_BUILDER), _v9("b", HAND_WRITTEN))


def test_unknown_eval_draft_spend_makes_the_cost_unknown() -> None:
    unknown = _v9("x", MODEL_BUILDER, unreported_usage=["EVAL_DRAFT"])
    summary = _summary(_v9("a", MODEL_BUILDER), unknown)
    assert summary.reports == 2 and summary.cost_n == 1 and summary.unknown_cost == ["x"]


def test_a_builder_with_no_saved_rate_keeps_time_not_dollars_even_with_a_fake_auditor() -> None:
    summary = _summary(_v9("a", MODEL_BUILDER | {"gpu_usd_per_hour": None}))
    assert summary.latency_n == 1 and summary.cost_n == 0
    assert summary.agents_rate_not_recorded == ["a"]


def test_hand_written_draft_runs_from_versions_8_and_9_pool() -> None:
    old = _record("old", cost_report_version=8, unreported_usage=[], by_state=DRAFTED)
    summary = _summary(old, _v9("new", HAND_WRITTEN))
    assert summary.reports == summary.cost_n == 2
    assert summary.setup["eval_builder_kind"] == "hand-written"


def test_frozen_suite_runs_from_versions_8_and_9_pool_with_no_drafter() -> None:
    frozen = {"AUDIT_RUN": {"total_usd": 0.5}}
    old = _record("old", cost_report_version=8, unreported_usage=[], by_state=frozen)
    summary = _summary(old, _v9("new", NO_DRAFT, by_state=frozen))
    assert summary.cost_n == 2 and summary.setup["eval_builder_kind"] is None
