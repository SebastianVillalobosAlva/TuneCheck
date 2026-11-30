"""Read the agents' model settings from the environment (decision 0009).

One server serves every agent. The five server settings are one group, taken whole from one
prefix, so a report never names a model, revision and key that were not set together:

    TUNECHECK_<AGENT>_BASE_URL            or   TUNECHECK_AGENT_BASE_URL
    TUNECHECK_<AGENT>_MODEL                    TUNECHECK_AGENT_MODEL
    TUNECHECK_<AGENT>_REVISION                 TUNECHECK_AGENT_REVISION
    TUNECHECK_<AGENT>_QUANTIZATION             TUNECHECK_AGENT_QUANTIZATION
    TUNECHECK_<AGENT>_API_KEY (optional)       TUNECHECK_AGENT_API_KEY (optional)

If any of the agent's own names is set, the whole group comes from the agent's names: the
four required ones must all be set (a missing one is named and the settings are refused), and
the shared names are not read, so the shared API key is never sent to the agent's own server.
If none is set, the whole group comes from the shared names. The two limits fall back one at
a time:

    TUNECHECK_<AGENT>_TIMEOUT_S                then   TUNECHECK_AGENT_TIMEOUT_S    (optional)
    TUNECHECK_<AGENT>_MAX_OUTPUT_TOKENS               TUNECHECK_AGENT_MAX_OUTPUT_TOKENS (optional)

<AGENT> is AUDITOR, BUILDER, DATA or TRAINING. A teammate who sets only the shared names
gets the same model for every agent. A missing required variable is named by its
agent-specific name.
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
SERVER_GROUP = (*REQUIRED, "API_KEY")


def env_name(
    agent: str,
    key: str,
) -> str:
    """The agent's own variable name, such as TUNECHECK_AUDITOR_BASE_URL."""
    return f"TUNECHECK_{agent.upper()}_{key}"


def _set(
    name: str,
) -> str:
    """The variable's value without surrounding blanks, or an empty string."""
    return os.environ.get(name, "").strip()


def _server_prefix(
    agent: str,
) -> str:
    """The prefix the server group is read from: the agent's own if it sets any, else shared."""
    own = f"TUNECHECK_{agent.upper()}"
    return own if any(_set(f"{own}_{key}") for key in SERVER_GROUP) else SHARED_PREFIX


def _number(
    agent: str,
    key: str,
    cast: Callable[[str], Any],
    default: float | int,
) -> Any:
    """An optional number: the agent's own value, else the shared one, else the default."""
    for name in (env_name(agent, key), f"{SHARED_PREFIX}_{key}"):
        raw = _set(name)
        if not raw:
            continue
        try:
            return cast(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
    return default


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
    prefix = _server_prefix(agent)
    group = {key: _set(f"{prefix}_{key}") for key in SERVER_GROUP}
    missing = [env_name(agent, key) for key in REQUIRED if not group[key]]
    if missing:
        raise ValueError(
            f"set {missing} in .env for the {agent.lower()}'s model (decision 0009): an agent "
            f"that sets any of its own server names must set all four of them (and then the "
            f"shared names are not read), or set the "
            f"shared {SHARED_PREFIX}_* names instead; API_KEY, TIMEOUT_S and MAX_OUTPUT_TOKENS "
            "are optional"
        )
    return {
        "base_url": group["BASE_URL"],
        "model": group["MODEL"],
        "revision": group["REVISION"],
        "quantization": group["QUANTIZATION"],
        "api_key": group["API_KEY"] or None,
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
