"""Read the agents' model settings from the environment (decision 0009).

One server serves every agent, so each agent reads its own variables first and falls back
to the shared ones:

    TUNECHECK_<AGENT>_BASE_URL            then   TUNECHECK_AGENT_BASE_URL
    TUNECHECK_<AGENT>_MODEL                      TUNECHECK_AGENT_MODEL
    TUNECHECK_<AGENT>_REVISION                   TUNECHECK_AGENT_REVISION
    TUNECHECK_<AGENT>_QUANTIZATION               TUNECHECK_AGENT_QUANTIZATION
    TUNECHECK_<AGENT>_API_KEY                    TUNECHECK_AGENT_API_KEY      (optional)
    TUNECHECK_<AGENT>_TIMEOUT_S                  TUNECHECK_AGENT_TIMEOUT_S    (optional)
    TUNECHECK_<AGENT>_MAX_OUTPUT_TOKENS          TUNECHECK_AGENT_MAX_OUTPUT_TOKENS (optional)

<AGENT> is AUDITOR, BUILDER, DATA or TRAINING. A teammate who sets only the shared names
gets the same model for every agent; one who sets an agent's own name overrides the shared
value for that agent only. A missing required variable is named by its agent-specific name.
"""

import logging
import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

from tunecheck.agent_model.client import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TIMEOUT_S,
    OpenAIChatClient,
)

logger = logging.getLogger(__name__)

SHARED_PREFIX = "TUNECHECK_AGENT"
REQUIRED = ("BASE_URL", "MODEL", "REVISION", "QUANTIZATION")


def env_name(
    agent: str,
    key: str,
) -> str:
    """The agent's own variable name, such as TUNECHECK_AUDITOR_BASE_URL."""
    return f"TUNECHECK_{agent.upper()}_{key}"


def _value(
    agent: str,
    key: str,
) -> str:
    """The agent's own value, else the shared one, else an empty string."""
    for name in (env_name(agent, key), f"{SHARED_PREFIX}_{key}"):
        found = os.environ.get(name, "").strip()
        if found:
            return found
    return ""


def _number(
    agent: str,
    key: str,
    cast: Callable[[str], Any],
    default: float | int,
) -> Any:
    """An optional number from the environment, or the default if it is not set."""
    raw = _value(agent, key)
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{env_name(agent, key)} must be a number, got {raw!r}") from None


def settings_from_env(
    agent: str,
    *,
    default_max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """The keyword arguments of `OpenAIChatClient` for one agent, from the environment.

    It does not load .env; the caller does that first, so a test can replace the loader.

    Args:
        agent: The agent's name in capitals, such as "AUDITOR".
        default_max_output_tokens: The agent's reply limit when none is set.

    Raises:
        ValueError: If a required variable is not set (naming every missing one), or a
            number is malformed.
    """
    missing = [env_name(agent, key) for key in REQUIRED if not _value(agent, key)]
    if missing:
        raise ValueError(
            f"set {missing} in .env for the {agent.lower()}'s model (decision 0009), or the "
            f"shared {SHARED_PREFIX}_* names; API_KEY, TIMEOUT_S and MAX_OUTPUT_TOKENS are optional"
        )
    return {
        "base_url": _value(agent, "BASE_URL"),
        "model": _value(agent, "MODEL"),
        "revision": _value(agent, "REVISION"),
        "quantization": _value(agent, "QUANTIZATION"),
        "api_key": _value(agent, "API_KEY") or None,
        "timeout_s": _number(agent, "TIMEOUT_S", float, DEFAULT_TIMEOUT_S),
        "max_output_tokens": _number(agent, "MAX_OUTPUT_TOKENS", int, default_max_output_tokens),
    }


def chat_client_from_env(
    agent: str,
    *,
    default_max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> OpenAIChatClient:
    """Build the shared client for an agent that has no wrapper, after loading .env.

    Raises:
        ValueError: As `settings_from_env`.
    """
    load_dotenv()
    return OpenAIChatClient(
        **settings_from_env(agent, default_max_output_tokens=default_max_output_tokens)
    )
