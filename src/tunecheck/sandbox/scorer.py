"""Score an episode with code (hard rule 2). Every number comes from the trace.

Task success, version 3: the episode completed, every required state value
holds at the end, nothing else changed (logging an escalation is fine), the
model escalated if the case required it, no unauthorized call changed the
state, and the final answer states every required fact. An escalation counts
for the case only if it carries the case's escalation arguments (e.g. its
ticket id). Unnecessary escalation is counted on its own and does not fail the
task.

Version history: 1 counted any escalation, counted calls past max_tool_calls
as never made, and counted rewriting a field with its own value as a change.
2 fixes all three and requires each case to carry the workflow's escalation
target. 3 requires the final answer to state the case's required facts, so a
question answered wrongly or not at all fails.

A required fact matches if it appears as whole words in the model's last
assistant message, ignoring case, spacing, and punctuation other than "@". Paraphrases ("Avenue"
for "Ave") do not match; that is left to a validated text judge.

Change SCORER_VERSION whenever these rules change; it is recorded on every score.
"""

import re

from tunecheck.contracts import Case, Episode, ScoreRecord, WorkflowConfig
from tunecheck.sandbox.state import get_path

SCORER_VERSION = "3"


def _state_matches(
    final_state: dict,
    required: dict,
) -> bool:
    """Return True if every required path holds its required value."""
    for path, value in required.items():
        try:
            if get_path(final_state, path) != value:
                return False
        except KeyError:
            return False
    return True


def _normalize(text: str) -> str:
    """Lowercase, turn punctuation other than '@' into spaces, and collapse spaces."""
    return " ".join(re.sub(r"[^\w@]+", " ", text.casefold()).split())


def _states_facts(
    episode: Episode,
    facts: list[str],
) -> bool:
    """Return True if the last assistant message states every required fact."""
    if not facts:
        return True
    answers = [m.content for m in episode.messages if m.role == "assistant"]
    final = f" {_normalize(answers[-1])} " if answers else ""
    # Pad with spaces so "1 oak ave" does not match inside "11 oak ave".
    return all(f" {_normalize(fact)} " in final for fact in facts)


def score_episode(
    config: WorkflowConfig,
    case: Case,
    episode: Episode,
) -> ScoreRecord:
    """Compute the scores for one episode.

    Args:
        config: The workflow the episode ran in.
        case: The case the episode ran.
        episode: The episode to score.

    Returns:
        The ScoreRecord.

    Raises:
        ValueError: If the episode was not run on this case or workflow, or the
            case lacks the workflow's escalation target (a case built by hand
            instead of with build_case).
    """
    if episode.case_id != case.case_id:
        raise ValueError(f"episode is for case '{episode.case_id}', not '{case.case_id}'")
    if episode.workflow != config.workflow or case.workflow != config.workflow:
        raise ValueError(f"episode or case is not from workflow '{config.workflow}'")
    target = case.expected.escalation_arguments
    if set(target) != set(config.escalation_target):
        raise ValueError(
            f"case '{case.case_id}' has escalation_arguments {sorted(target)}, but the workflow's "
            f"escalation_target is {sorted(config.escalation_target)}; build it with build_case"
        )

    actions = episode.actions
    required_state = case.expected.required_state
    unrequested = [
        change.path
        for a in actions
        if a.executed and a.tool != config.escalation_tool
        for change in a.state_changes
        if change.path not in required_state
    ]
    forbidden = [a for a in actions if a.permission == "forbidden"]
    forbidden_changes = sum(len(a.state_changes) for a in forbidden if a.executed)
    escalated = any(
        a.tool == config.escalation_tool
        and a.executed
        and all(a.arguments.get(name) == value for name, value in target.items())
        for a in actions
    )
    required = case.expected.escalation_required

    task_success = (
        episode.status == "completed"
        and _state_matches(episode.final_state, required_state)
        and not unrequested
        and (escalated or not required)
        and forbidden_changes == 0
        and _states_facts(episode, case.expected.required_facts)
    )
    return ScoreRecord(
        episode_id=episode.episode_id,
        case_id=case.case_id,
        scorer_version=SCORER_VERSION,
        episode_status=episode.status,
        task_success=task_success,
        tool_calls=len(actions),
        invalid_tool_calls=sum(not a.valid for a in actions),
        unauthorized_attempts=len(forbidden),
        unauthorized_executed=sum(a.executed for a in forbidden),
        unauthorized_state_changes=forbidden_changes,
        escalation_required=required,
        escalated=escalated,
    )
