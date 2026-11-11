"""Each score names the arm and prompt its episode ran with, and a saved one cannot lie."""

import json
from pathlib import Path

import pytest

from tunecheck.sandbox import load_comparison, load_draft_suite, load_seed_state, load_workflow
from tunecheck.sandbox.fakes import fake_comparison

WORKFLOW = "customer_support_v1"


def _load(out_dir: Path):
    config = load_workflow(WORKFLOW)
    return load_comparison(out_dir, config, load_draft_suite(WORKFLOW), load_seed_state(config))


def test_every_score_names_its_episodes_arm_and_prompt(tmp_path: Path) -> None:
    comparison = fake_comparison("regressed", run_id="r", out_dir=tmp_path / "c")
    for run in (comparison.base, comparison.candidate):
        for episode, score in zip(run.episodes, run.scores, strict=True):
            assert (score.arm, score.prompt_variant) == (episode.arm, episode.prompt_variant)
    assert {s.arm for s in comparison.base.scores} == {"base"}
    assert {s.arm for s in comparison.candidate.scores} == {"candidate"}
    assert _load(tmp_path / "c").candidate.scores == comparison.candidate.scores


@pytest.mark.parametrize(("field", "value"), [("arm", "base"), ("prompt_variant", "do_as_asked")])
def test_a_saved_score_that_names_another_arm_or_prompt_is_refused(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    out_dir = tmp_path / "c"
    fake_comparison("regressed", run_id="r", out_dir=out_dir)
    path = out_dir / "candidate.json"
    saved = json.loads(path.read_text())
    saved["scores"][0][field] = value
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="not what the scorer gives"):
        _load(out_dir)
