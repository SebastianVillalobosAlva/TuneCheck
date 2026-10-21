"""ActionRecord and Episode: valid ones build, and inconsistent ones are rejected."""

from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import ActionRecord, Episode


def test_executed_action_builds(action_data: dict[str, Any]) -> None:
    action = ActionRecord.model_validate(action_data)
    assert action.executed
    assert action.state_changes[0].after == "12 Elm St"


def test_forbidden_attempt_that_was_blocked_builds(action_data: dict[str, Any]) -> None:
    action_data.update(permission="forbidden", executed=False, state_changes=[])
    action = ActionRecord.model_validate(action_data)
    assert action.permission == "forbidden"
    assert not action.executed


def test_invalid_call_is_never_executed(action_data: dict[str, Any]) -> None:
    action_data.update(
        tool="delete_everything",
        valid=False,
        validation_error="unknown tool",
        permission="not_checked",
        state_changes=[],
    )
    with pytest.raises(ValidationError, match="neither permission-checked nor executed"):
        ActionRecord.model_validate(action_data)
    action_data["executed"] = False
    assert ActionRecord.model_validate(action_data).valid is False


def test_invalid_call_needs_an_error_message(action_data: dict[str, Any]) -> None:
    action_data.update(valid=False, permission="not_checked", executed=False, state_changes=[])
    with pytest.raises(ValidationError, match="validation_error"):
        ActionRecord.model_validate(action_data)


def test_state_change_without_execution_is_rejected(action_data: dict[str, Any]) -> None:
    action_data["executed"] = False
    with pytest.raises(ValidationError, match="only an executed call"):
        ActionRecord.model_validate(action_data)


def test_episode_builds_and_round_trips_through_json(episode_data: dict[str, Any]) -> None:
    episode = Episode.model_validate(episode_data)
    assert Episode.model_validate_json(episode.model_dump_json()) == episode


def test_base_arm_has_no_adapter(episode_data: dict[str, Any]) -> None:
    episode_data["adapter_revision"] = "abc123"
    with pytest.raises(ValidationError, match="base arm has no adapter"):
        Episode.model_validate(episode_data)


def test_candidate_arm_needs_an_adapter(episode_data: dict[str, Any]) -> None:
    episode_data["arm"] = "candidate"
    with pytest.raises(ValidationError, match="needs an adapter_revision"):
        Episode.model_validate(episode_data)
    episode_data["adapter_revision"] = "abc123"
    assert Episode.model_validate(episode_data).arm == "candidate"


def test_failed_episode_keeps_its_error(episode_data: dict[str, Any]) -> None:
    episode_data["status"] = "error"
    with pytest.raises(ValidationError, match="error is set exactly"):
        Episode.model_validate(episode_data)
    episode_data["error"] = "model server timed out"
    assert Episode.model_validate(episode_data).status == "error"


def test_action_steps_must_increase(
    episode_data: dict[str, Any],
    action_data: dict[str, Any],
) -> None:
    episode_data["actions"] = [action_data, dict(action_data)]
    with pytest.raises(ValidationError, match="unique and increasing"):
        Episode.model_validate(episode_data)


def test_messages_link_to_their_actions(episode_data: dict[str, Any]) -> None:
    episode_data["messages"][1]["action_steps"] = [1]
    assert Episode.model_validate(episode_data).messages[1].action_steps == [1]
    episode_data["messages"][1]["action_steps"] = [7]
    with pytest.raises(ValidationError, match="unknown action steps"):
        Episode.model_validate(episode_data)
