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
