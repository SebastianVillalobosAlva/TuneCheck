"""Re-scoring saved episodes: today's scorer, the exact changes, and the originals untouched.

A scorer change is simulated the way it leaves things on disk: a run saved
with scores under an older scorer version that differ from what today's
scorer gives.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Episode, Suite, WorkflowConfig, content_hash
from tunecheck.sandbox import (
    SCORER_VERSION,
    ScoreChange,
    episodes_digest,
    load_comparison,
    load_draft_suite,
    load_run,
    rescore_comparison,
    rescore_run,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import FAKE_BASE, fake_comparison, ideal_calls, scripted_agent
from tunecheck.sandbox.rescore import ABSENT


@pytest.fixture
def suite() -> Suite:
    return load_draft_suite("customer_support_v1")


def _saved(config: WorkflowConfig, suite: Suite, seed: dict[str, Any], path: Path) -> Path:
    factory = lambda case: scripted_agent(case, ideal_calls(seed, case))  # noqa: E731
    save_run(path, run_suite(config, suite, seed, factory, FAKE_BASE, "r"))
    return path


def _as_older_scorer(path: Path, edit_scores) -> None:
    """Rewrite a saved run as if an older scorer, version "3", had scored it."""
    data = json.loads(path.read_text())
    data["scorer_version"] = "3"
    for score in data["scores"]:
        score["scorer_version"] = "3"
    edit_scores(data["scores"])
    path.write_text(json.dumps(data))


def test_a_run_under_todays_scorer_rescores_to_itself(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")
    run, changes = rescore_run(path, config, suite, seed)
    assert changes == []
    assert run == load_run(path, config, suite, seed)


def test_an_older_scorers_run_gets_todays_scores_and_lists_each_change(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")

    def older(scores: list[dict[str, Any]]) -> None:
        scores[0]["task_success"] = False
        scores[3]["unauthorized_attempts"] = 2
        scores[3]["tool_calls"] = 9

    _as_older_scorer(path, older)
    before = path.read_bytes()
    run, changes = rescore_run(path, config, suite, seed)

    assert run.scorer_version == SCORER_VERSION
    assert {s.scorer_version for s in run.scores} == {SCORER_VERSION}
    ids = [score.episode_id for score in run.scores]
    assert changes == [
        ScoreChange(ids[0], "task_success", False, True),
        ScoreChange(ids[3], "tool_calls", 9, run.scores[3].tool_calls),
        ScoreChange(ids[3], "unauthorized_attempts", 2, 0),
    ]
    assert str(changes[0]) == f"{ids[0]}: task_success False -> True"
    assert path.read_bytes() == before  # The original is never changed.
    save_run(tmp_path / "rescored.json", run)
    assert load_run(tmp_path / "rescored.json", config, suite, seed) == run


def test_score_records_of_an_older_shape_are_rescored_and_the_field_changes_listed(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    """Old scores are set aside, not loaded, so a field added or dropped since does not block it."""
    path = _saved(config, suite, seed, tmp_path / "run.json")

    def older_shape(scores: list[dict[str, Any]]) -> None:
        for score in scores:
            del score["invalid_tool_calls"]
            score["legacy_field"] = 1

    _as_older_scorer(path, older_shape)
    run, changes = rescore_run(path, config, suite, seed)
    assert all(score.invalid_tool_calls == 0 for score in run.scores)
    first = run.scores[0].episode_id
    assert (
        ScoreChange(first, "invalid_tool_calls", ABSENT, 0) in changes
    )  # Added by the new scorer.
    assert ScoreChange(first, "legacy_field", 1, ABSENT) in changes  # Removed by it.
    assert {c.field for c in changes} == {"invalid_tool_calls", "legacy_field"}
    assert (
        str(ScoreChange(first, "legacy_field", 1, ABSENT)) == f"{first}: legacy_field 1 -> <absent>"
    )


def _edit_cs010_to_pass(out_dir: Path) -> None:
    """Replace a failed candidate episode with the base's passing one, keeping id, arm, adapter."""
    base = json.loads((out_dir / "base.json").read_text())
    path = out_dir / "candidate.json"
    cand = json.loads(path.read_text())
    index = next(i for i, e in enumerate(cand["episodes"]) if e["case_id"] == "cs-010")
    assert not cand["scores"][index]["task_success"]
    keep = {k: cand["episodes"][index][k] for k in ("episode_id", "arm", "adapter_revision")}
    cand["episodes"][index] = base["episodes"][index] | {
        k: v for k, v in keep.items() if k in base["episodes"][index]
    }
    # Recompute the digest, as someone who edits a run on purpose could (0007 limit).
    cand["episodes_sha256"] = episodes_digest([Episode.model_validate(e) for e in cand["episodes"]])
    path.write_text(json.dumps(cand))


def test_an_edited_episode_is_refused_when_every_version_is_today_s(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    _edit_cs010_to_pass(old_dir)
    with pytest.raises(ValueError, match="not what the scorer gives"):
        load_comparison(old_dir, config, suite, seed)  # The loader refuses it too.
    with pytest.raises(ValueError, match=r"candidate\.json.*cs-010.*edited since"):
        rescore_comparison(old_dir, new_dir, config, suite, seed)
    assert not new_dir.exists()


def test_an_untouched_run_with_today_s_versions_rescores_to_zero_changes(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    _, changes = rescore_comparison(old_dir, new_dir, config, suite, seed)
    assert changes == {"base": [], "candidate": []}
    load_comparison(new_dir, config, suite, seed)


def test_a_real_version_difference_still_rescores_and_lists_changes(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    _edit_cs010_to_pass(old_dir)
    # Same edit, but the run now says an older scorer wrote it: the limit in the docstring.
    path = old_dir / "candidate.json"
    data = json.loads(path.read_text())
    data["scorer_version"] = "3"
    for score in data["scores"]:
        score["scorer_version"] = "3"
    path.write_text(json.dumps(data))
    _, changes = rescore_comparison(old_dir, new_dir, config, suite, seed)
    assert {c.episode_id for c in changes["candidate"]} == {"r-candidate-cs-010"}
    assert changes["base"] == []


def test_a_saved_base_folder_is_refused_before_anything_is_written(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    (old_dir / "pairing.json").write_text("{}")
    with pytest.raises(ValueError, match="saved-base comparison is not supported yet"):
        rescore_comparison(old_dir, new_dir, config, suite, seed)
    assert not new_dir.exists()


def test_recorded_prompt_hashes_are_kept(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    """They say what the model was shown; the prompt does not change a score."""
    path = _saved(config, suite, seed, tmp_path / "run.json")
    data = json.loads(path.read_text())
    data["prompt_hashes"] = {role: "0" * 16 for role in data["prompt_hashes"]}
    path.write_text(json.dumps(data))
    run, _ = rescore_run(path, config, suite, seed)
    assert set(run.prompt_hashes.values()) == {"0" * 16}


def _other_suite(suite: Suite) -> Suite:
    """The same cases with each request reworded: another revision of the suite."""
    cases = [
        Case.model_validate(c.model_dump() | {"request": c.request + " Thanks."})
        for c in suite.cases
    ]
    return Suite(workflow=suite.workflow, revision=content_hash(cases), cases=cases)


@pytest.mark.parametrize("change", ["suite", "workflow", "seed"])
def test_a_run_from_other_conditions_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    change: str,
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")
    arguments = {"config": config, "suite": suite, "seed_state": seed}
    if change == "suite":
        arguments["suite"] = _other_suite(suite)
        match = "suite_ref"
    elif change == "workflow":
        arguments["config"] = config.model_copy(update={"task": config.task + " Be quick."})
        match = "workflow_hash"
    else:
        arguments["seed_state"] = seed | {"escalations": [{"ticket_id": "T0", "reason": "x"}]}
        match = "seed_state_hash"
    with pytest.raises(ValueError, match=match):
        rescore_run(path, **arguments)


def test_episodes_for_unknown_cases_or_missing_scores_are_refused(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    path = _saved(config, suite, seed, tmp_path / "run.json")
    short = Suite(
        workflow=suite.workflow,
        revision=content_hash(suite.cases[:-1]),
        cases=suite.cases[:-1],
    )
    with pytest.raises(ValueError, match="not in"):
        rescore_run(path, config, short, seed)

    data = json.loads(path.read_text())
    data["scores"] = data["scores"][:-1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="24 scores for 25 episodes"):
        rescore_run(path, config, suite, seed)


def test_a_comparison_is_rescored_into_a_new_folder(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    _as_older_scorer(old_dir / "candidate.json", lambda s: s[0].update(task_success=False))
    _as_older_scorer(old_dir / "base.json", lambda s: None)
    old_bytes = {p.name: p.read_bytes() for p in old_dir.iterdir()}

    comparison, changes = rescore_comparison(old_dir, new_dir, config, suite, seed)

    assert changes["base"] == []
    assert [c.field for c in changes["candidate"]] == ["task_success"]
    assert {p.name: p.read_bytes() for p in old_dir.iterdir()} == old_bytes
    assert load_comparison(new_dir, config, suite, seed).candidate == comparison.candidate
    with pytest.raises(FileExistsError):
        rescore_comparison(old_dir, new_dir, config, suite, seed)


def test_nothing_is_written_when_either_arm_cannot_be_rescored(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("regressed", run_id="r", out_dir=old_dir)
    with pytest.raises(ValueError, match="suite_ref"):
        rescore_comparison(old_dir, new_dir, config, _other_suite(suite), seed)
    assert not new_dir.exists()


def test_a_suite_edited_after_it_was_built_is_refused(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    """Its revision would still match the run's, so only verify() catches scoring against it."""
    path = _saved(config, suite, seed, tmp_path / "run.json")
    suite.cases[0].expected.required_state.clear()
    with pytest.raises(ValueError, match="changed after it was built"):
        rescore_run(path, config, suite, seed)


def test_an_existing_empty_folder_is_not_written_into(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    fake_comparison("unchanged", run_id="r", out_dir=old_dir)
    new_dir.mkdir()
    with pytest.raises(FileExistsError):
        rescore_comparison(old_dir, new_dir, config, suite, seed)
    assert list(new_dir.iterdir()) == []


def test_a_score_recorded_under_an_older_scorer_counts_as_a_version_difference(
    config: WorkflowConfig, suite: Suite, seed: dict[str, Any], tmp_path: Path
) -> None:
    """The header says today's version but one score says "3": that score may be stale."""
    path = _saved(config, suite, seed, tmp_path / "run.json")
    data = json.loads(path.read_text())
    data["scores"][0]["scorer_version"] = "3"
    data["scores"][0]["task_success"] = False
    path.write_text(json.dumps(data))
    _, changes = rescore_run(path, config, suite, seed)
    assert [c.field for c in changes] == ["task_success"]
