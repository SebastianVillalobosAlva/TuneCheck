"""The auditor pilot (experiments/auditor_pilot.py), with scripted models and no server.

The fakes are scripted, so each kind's comparison is the same every time. The tests build
one of each up front to script models that submit accepted findings, and mix in models that
never submit and models whose server fails, so every outcome is counted and the pass rule
is applied to what happened.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from experiments.auditor_pilot import FAKES, SUMMARY_FILE, run_pilot
from tunecheck.audit import AuditorModel, AuditorServerError, ScriptedAuditorModel
from tunecheck.audit.auditor import AUDITOR_PROMPT_VERSION, _pipeline_model
from tunecheck.audit.scores import build_score_summary
from tunecheck.sandbox.fakes import fake_comparison


@pytest.fixture(scope="module")
def good_turns(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, list]:
    """For each fake, the turns of a model whose findings are accepted."""
    root = tmp_path_factory.mktemp("pilot_scripts")
    turns = {}
    for kind in FAKES:
        fake_comparison(kind, run_id=f"script-{kind}", out_dir=root / kind)
        summary, _ = build_score_summary(
            root / kind,
            candidate_source="imported",
            dataset_revision=None,
            sealed_mapping_sha256=None,
            k=2,
        )
        turns[kind] = list(_pipeline_model(summary).turns)
        turns["suite_revision"] = summary.versions.suite_ref.split("@", 1)[1]
    return turns


class _Failing:
    """A model whose server fails on the first turn."""

    name = "failing-stand-in@abc, bf16"

    def respond(self, messages, tools):
        raise AuditorServerError("HTTP 503")


def _queue(
    plan: list[str],
    good_turns: dict[str, list],
    runs: int,
) -> Callable[[], AuditorModel]:
    """model_for, giving one model per audit in the pilot's order (each fake, runs times).

    plan[i] is "good", "silent" (never submits) or "fail" for audit i.
    """
    order = [kind for kind in FAKES for _ in range(runs)]
    models = []
    for kind, behaviour in zip(order, plan, strict=True):
        if behaviour == "good":
            models.append(
                ScriptedAuditorModel(turns=list(good_turns[kind]), name="stand-in@abc, bf16")
            )
        elif behaviour == "silent":
            models.append(ScriptedAuditorModel(turns=[], name="stand-in@abc, bf16"))
        else:
            models.append(_Failing())
    return lambda: models.pop(0)


def test_a_model_that_finishes_every_audit_passes(tmp_path: Path, good_turns) -> None:
    summary = run_pilot(
        tmp_path / "pilot",
        _queue(["good"] * 4, good_turns, runs=2),
        runs=2,
        max_steps=5,
        max_tokens=10_000,
        pass_at=3,
    )

    assert summary["passed"] and summary["investigated"] == 4 and summary["audits"] == 4
    assert summary["by_fake"]["regressed"]["investigated"] == 2
    assert summary["by_fake"]["unchanged"]["investigated"] == 2
    assert summary["auditor_models"] == [
        f"stand-in@abc, bf16; auditor prompt v{AUDITOR_PROMPT_VERSION}"
    ]
    assert summary["suite_refs"] == [f"customer_support_v1@{good_turns['suite_revision']}"]
    assert all(run["suite_ref"] == summary["suite_refs"][0] for run in summary["runs"])
    assert summary["stopped_early"] is None
    assert summary["steps"] == {"median": 2, "min": 2, "max": 2}
    saved = json.loads((tmp_path / "pilot" / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved == summary


def test_fallbacks_and_server_failures_are_counted_and_can_fail_the_rule(
    tmp_path: Path, good_turns
) -> None:
    plan = ["good", "silent", "fail", "good"]
    summary = run_pilot(
        tmp_path / "pilot",
        _queue(plan, good_turns, runs=2),
        runs=2,
        max_steps=2,
        max_tokens=10_000,
        pass_at=3,
    )

    assert not summary["passed"] and summary["investigated"] == 2
    assert summary["audits"] == 4  # Every audit is kept, the failed one included.
    assert summary["by_fake"]["regressed"] == {"investigated": 1, "fallback": 1, "server_error": 0}
    assert summary["by_fake"]["unchanged"] == {"investigated": 1, "fallback": 0, "server_error": 1}
    assert summary["fallback_reasons"] == ["it reached the 2-turn limit"]
    assert summary["server_errors"] == ["HTTP 503"]
    assert not (tmp_path / "pilot" / "unchanged-1" / "report.json").exists()
    assert [run["outcome"] for run in summary["runs"]] == [
        "investigated",
        "fallback",
        "server_error",
        "investigated",
    ]


def test_an_existing_folder_is_refused_so_two_pilots_never_mix(tmp_path: Path, good_turns) -> None:
    (tmp_path / "pilot").mkdir()
    with pytest.raises(FileExistsError):
        run_pilot(
            tmp_path / "pilot",
            _queue(["good"] * 2, good_turns, runs=1),
            runs=1,
            max_steps=5,
            max_tokens=10_000,
            pass_at=1,
        )


@pytest.mark.parametrize(
    ("runs", "pass_at", "max_steps", "match"),
    [
        (0, 1, 5, "runs must be"),
        (1, 0, 5, "pass_at must be"),
        (1, 3, 5, "more than the 2 audits"),
        (2.5, 1, 5, "runs must be"),
        (1, 1, 0, "whole numbers of at least 1"),
    ],
)
def test_bad_settings_are_refused_before_anything_is_built(
    tmp_path: Path, runs, pass_at, max_steps, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_pilot(
            tmp_path / "pilot",
            lambda: ScriptedAuditorModel([]),
            runs=runs,
            max_steps=max_steps,
            max_tokens=10_000,
            pass_at=pass_at,
        )
    assert not (tmp_path / "pilot").exists()


def test_the_command_line_refuses_missing_settings_before_building_anything(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    from experiments import auditor_pilot
    from tunecheck.audit import openai_auditor

    monkeypatch.setattr(openai_auditor, "load_dotenv", lambda: False)
    for name in ("BASE_URL", "MODEL", "REVISION", "QUANTIZATION", "API_KEY"):
        monkeypatch.delenv(f"TUNECHECK_AUDITOR_{name}", raising=False)
    argv = ["auditor_pilot", "--out", str(tmp_path / "pilot"), "--runs", "1"]
    argv += ["--max-steps", "5", "--max-tokens", "1000", "--pass-at", "1"]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):
        auditor_pilot.main()
    assert "TUNECHECK_AUDITOR_REVISION" in capsys.readouterr().err
    assert not (tmp_path / "pilot").exists()


class _Misconfigured:
    """A model whose server refuses the request, as a wrong model id or key would."""

    name = "misconfigured@abc, bf16"

    def respond(self, messages, tools):
        raise ValueError("HTTP 404: no such model")


def test_a_configuration_error_stops_the_pilot_but_keeps_a_partial_summary(
    tmp_path: Path, good_turns
) -> None:
    first = ScriptedAuditorModel(turns=list(good_turns["regressed"]), name="stand-in@abc, bf16")
    models = [first, _Misconfigured()]

    with pytest.raises(ValueError, match="no such model"):
        run_pilot(
            tmp_path / "pilot",
            lambda: models.pop(0),
            runs=2,
            max_steps=5,
            max_tokens=10_000,
            pass_at=1,
        )

    saved = json.loads((tmp_path / "pilot" / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved["stopped_early"] == "ValueError: HTTP 404: no such model"
    assert saved["audits"] == 1 and saved["investigated"] == 1
    assert saved["passed"] is False  # Stopped early, so it never passes, even at pass_at=1.
