"""Sandbox public interface. Other sections import from here only.

Typical use:

    config = load_workflow("customer_support_v1")
    seed = load_seed_state(config)
    episode = run_episode(config, case, seed, model, settings, suite_revision, episode_id)
    score = score_episode(config, case, episode)
"""

from tunecheck.sandbox.expected import EXPECTED_VERSION, build_case, compute_expected
from tunecheck.sandbox.loader import load_seed_state, load_workflow
from tunecheck.sandbox.model import (
    ChatModel,
    ModelTurn,
    ScriptedModel,
    ToolCall,
    to_openai_tools,
)
from tunecheck.sandbox.runner import RunSettings, run_episode, system_prompt
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode

__all__ = [
    "EXPECTED_VERSION",
    "SCORER_VERSION",
    "ChatModel",
    "ModelTurn",
    "RunSettings",
    "ScriptedModel",
    "ToolCall",
    "build_case",
    "compute_expected",
    "load_seed_state",
    "load_workflow",
    "run_episode",
    "score_episode",
    "system_prompt",
    "to_openai_tools",
]
