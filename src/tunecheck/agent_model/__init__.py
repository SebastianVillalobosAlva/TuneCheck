"""The shared client for the agents' self-hosted model (decision 0009).

Every section may import from here: it holds no workflow, scoring or run logic, only the
transport to the one model server the four non-orchestrator agents use. Each section wraps
`OpenAIChatClient` in a thin adapter for its own turn type.
"""

from tunecheck.agent_model.client import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TIMEOUT_S,
    ModelCall,
    ModelServerError,
    ModelTurn,
    OpenAIChatClient,
    check_settings,
    new_http_client,
)
from tunecheck.agent_model.config import (
    SHARED_PREFIX,
    chat_client_from_env,
    env_name,
    settings_from_env,
)

__all__ = [
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_TIMEOUT_S",
    "SHARED_PREFIX",
    "ModelCall",
    "ModelServerError",
    "ModelTurn",
    "OpenAIChatClient",
    "chat_client_from_env",
    "check_settings",
    "env_name",
    "new_http_client",
    "settings_from_env",
]
