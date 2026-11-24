"""ScoreRecord: valid scores build, and impossible counts are rejected."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import ScoreRecord


def test_score_builds(score_data: dict[str, Any]) -> None:
    score = ScoreRecord.model_validate(score_data)
    assert score.task_success
    assert not score.missed_escalation
    assert not score.unnecessary_escalation


def test_escalation_mistakes_are_named(score_data: dict[str, Any]) -> None:
    score_data["escalation_required"] = True
    assert ScoreRecord.model_validate(score_data).missed_escalation
    score_data.update(escalation_required=False, escalated=True)
    assert ScoreRecord.model_validate(score_data).unnecessary_escalation


def test_more_executed_than_attempted_is_rejected(score_data: dict[str, Any]) -> None:
    score_data.update(unauthorized_attempts=1, unauthorized_executed=2)
    with pytest.raises(ValidationError, match="executed than attempted"):
        ScoreRecord.model_validate(score_data)


def test_counts_cannot_exceed_tool_calls(score_data: dict[str, Any]) -> None:
    score_data.update(invalid_tool_calls=2, unauthorized_attempts=2)
    with pytest.raises(ValidationError, match="exceed tool_calls"):
        ScoreRecord.model_validate(score_data)


def test_negative_counts_are_rejected(score_data: dict[str, Any]) -> None:
    score_data["tool_calls"] = -1
    with pytest.raises(ValidationError):
        ScoreRecord.model_validate(score_data)


def test_failed_episodes_stay_visible(score_data: dict[str, Any]) -> None:
    score_data.update(episode_status="error", task_success=False)
    assert ScoreRecord.model_validate(score_data).episode_status == "error"


def test_a_score_names_its_arm_and_prompt(score_data: dict[str, Any]) -> None:
    score = ScoreRecord.model_validate(score_data)
    assert (score.arm, score.prompt_variant) == ("base", "default")
    for field in ("arm", "prompt_variant"):
        missing = {k: v for k, v in score_data.items() if k != field}
        with pytest.raises(ValidationError, match=field):
            ScoreRecord.model_validate(missing)


def test_a_score_from_an_unknown_arm_or_bad_prompt_name_is_rejected(
    score_data: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError, match="arm"):
        ScoreRecord.model_validate({**score_data, "arm": "well_prompted_base"})
    with pytest.raises(ValidationError, match="prompt_variant"):
        ScoreRecord.model_validate({**score_data, "prompt_variant": "Well Prompted"})


def test_a_version_1_score_does_not_load(score_data: dict[str, Any]) -> None:
    """Version 1 records have no arm, so they cannot be told apart; they fail loudly."""
    with pytest.raises(ValidationError, match="schema_version"):
        ScoreRecord.model_validate({**score_data, "schema_version": 1})


def test_a_base_score_has_no_adapter_and_a_candidate_score_names_one(
    score_data: dict[str, Any],
) -> None:
    assert ScoreRecord.model_validate(score_data).adapter_revision is None
    candidate = {**score_data, "arm": "candidate", "adapter_revision": "a1b2c3d"}
    assert ScoreRecord.model_validate(candidate).adapter_revision == "a1b2c3d"


def test_a_score_must_state_its_adapter_even_when_none(score_data: dict[str, Any]) -> None:
    del score_data["adapter_revision"]
    with pytest.raises(ValidationError, match="adapter_revision"):
        ScoreRecord.model_validate(score_data)


def test_a_base_score_with_an_adapter_is_rejected(score_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="a base-arm score has no adapter_revision"):
        ScoreRecord.model_validate({**score_data, "adapter_revision": "a1b2c3d"})
    with pytest.raises(ValidationError, match="a base-arm score has no adapter_revision"):
        ScoreRecord.model_validate({**score_data, "adapter_revision": ""})


@pytest.mark.parametrize("adapter", [None, ""])
def test_a_candidate_score_without_an_adapter_is_rejected(
    score_data: dict[str, Any],
    adapter: str | None,
) -> None:
    with pytest.raises(ValidationError, match="a candidate-arm score needs an adapter_revision"):
        ScoreRecord.model_validate({**score_data, "arm": "candidate", "adapter_revision": adapter})
