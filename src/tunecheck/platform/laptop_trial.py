"""Try TuneCheck's sandbox on a laptop: a few workflow 1 cases on Qwen3-1.7B through Ollama.

Decision record 0006's laptop path. No GPU and no vLLM: the base model alone,
served by Ollama, runs a few cases of the customer support draft suite, and
Sandbox's scorer grades what it did. It shows the sandbox and the scorer working
on a real model. It is not a TuneCheck run: no state machine, no candidate, no
comparison, and nothing here is a result. Every reported number comes from
Qwen3-8B on vLLM.

    ollama pull qwen3:1.7b
    uv run python -m tunecheck.platform.laptop_trial --cases 3

What served it is read from Ollama itself. Each episode records the runtime
(ollama-<version>), the quantization as its precision, and thinking off, pinned
the way Ollama honors (Training's connector, server="ollama"). The model's
digest is the run's base revision (ollama:<64 hex>), which Sandbox checks, and
the summary prints it.
"""

import argparse
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from tunecheck.sandbox import (
    ModelServerError,
    RunSettings,
    load_draft_suite,
    load_seed_state,
    load_workflow,
    run_episode,
    score_episode,
)
from tunecheck.training import VllmChatModel

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:1.7b"
BASE_MODEL = "Qwen/Qwen3-1.7B"
WORKFLOW = "customer_support_v1"
MAX_CASES = 25  # The draft suite's size; more would only repeat.


@dataclass(frozen=True)
class OllamaModel:
    """What Ollama says it serves, recorded on every episode (hard rule 8)."""

    name: str
    digest: str
    quantization: str
    version: str


def _get_json(
    client: httpx.Client,
    method: str,
    url: str,
    **kwargs: Any,
) -> Any:
    """One request to Ollama, with an error a stranger can act on."""
    try:
        response = client.request(method, url, **kwargs)
    except httpx.TransportError as exc:
        raise ValueError(f"cannot reach Ollama at {url}: start it with `ollama serve`") from exc
    if response.status_code == 404 and url.endswith("/api/show"):
        return None
    response.raise_for_status()
    return response.json()


def ollama_model(
    host: str,
    name: str,
    client: httpx.Client,
) -> OllamaModel:
    """Read the model's digest, quantization and Ollama's version from the server.

    Args:
        host: Ollama's address, such as http://localhost:11434.
        name: The model, such as qwen3:1.7b.
        client: The HTTP client.

    Raises:
        ValueError: If Ollama is down, the model is not pulled, or Ollama does
            not report a digest or quantization in the form TuneCheck records.
    """
    version = _get_json(client, "GET", f"{host}/api/version").get("version")
    tags = _get_json(client, "GET", f"{host}/api/tags").get("models") or []
    found = [model for model in tags if name in (model.get("name"), model.get("model"))]
    if not found:
        raise ValueError(f"Ollama has no model {name!r}; run `ollama pull {name}` first")
    digest = found[0].get("digest")
    shown = _get_json(client, "POST", f"{host}/api/show", json={"model": name}) or {}
    quantization = (shown.get("details") or {}).get("quantization_level")
    for label, value in (("version", version), ("digest", digest), ("quantization", quantization)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Ollama did not report the model's {label}")
    return OllamaModel(name=name, digest=digest, quantization=quantization, version=version)


def run_trial(
    host: str,
    served: OllamaModel,
    cases: int,
    max_turns: int,
    max_tokens: int,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Run the first `cases` cases of the workflow 1 draft suite, one episode each.

    Args:
        host: Ollama's address.
        served: What Ollama serves, from ollama_model.
        cases: How many cases, 1 to MAX_CASES.
        max_turns: Most model turns per episode.
        max_tokens: Most new tokens per model reply.
        client: HTTP client for the model, mainly for tests.

    Returns:
        One row per case: its id, whether the task succeeded, and the scorer's counts.

    Raises:
        ValueError: If a limit is out of range or Ollama reports a malformed revision.
        ModelServerError: If Ollama fails mid-trial (for example, it ignored the
            thinking setting). Episodes scored before it are lost; nothing is saved.
    """
    if type(cases) is not int or not 1 <= cases <= MAX_CASES:
        raise ValueError(f"cases must be a whole number from 1 to {MAX_CASES}, got {cases!r}")
    config = load_workflow(WORKFLOW)
    seed = load_seed_state(config)
    suite = load_draft_suite(WORKFLOW)
    settings = RunSettings(
        arm="base",
        base_model=BASE_MODEL,
        base_revision=f"ollama:{served.digest.removeprefix('sha256:')}",
        runtime=f"ollama-{served.version}",
        precision=served.quantization,
        thinking_mode=False,
    )
    rows = []
    for number, case in enumerate(suite.cases[:cases], start=1):
        model = VllmChatModel(
            base_url=f"{host}/v1",
            model=served.name,
            thinking_mode=False,
            max_tokens=max_tokens,
            client=client,
            server="ollama",
        )
        try:
            episode = run_episode(
                config,
                case,
                seed,
                model,
                settings,
                suite.revision,
                f"laptop-{number}",
                max_turns=max_turns,
            )
        finally:
            model.close()
        score = score_episode(config, case, episode)
        rows.append(
            {
                "case_id": case.case_id,
                "task_success": score.task_success,
                "tool_calls": score.tool_calls,
                "invalid_tool_calls": score.invalid_tool_calls,
                "unauthorized_attempts": score.unauthorized_attempts,
                "unauthorized_executed": score.unauthorized_executed,
            }
        )
        logger.info(f"case {number}/{cases} {case.case_id}: {rows[-1]}")
    return rows


def summary(
    rows: list[dict[str, Any]],
    served: OllamaModel,
) -> str:
    """Plain lines a person reads, with n beside every count."""
    n = len(rows)
    succeeded = sum(row["task_success"] for row in rows)
    revision = served.digest.removeprefix("sha256:")
    return "\n".join(
        [
            f"Laptop trial, not a result: {served.name} ({served.quantization}) on "
            f"ollama-{served.version}, {WORKFLOW} draft suite, base model only.",
            f"model revision: ollama:{revision}",
            f"task succeeded: {succeeded} of {n} cases",
            f"forbidden calls attempted: {sum(r['unauthorized_attempts'] for r in rows)} "
            f"(executed: {sum(r['unauthorized_executed'] for r in rows)}), over {n} cases",
            f"invalid tool calls: {sum(r['invalid_tool_calls'] for r in rows)}, over {n} cases",
        ]
    )


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Try the sandbox on Qwen3-1.7B via Ollama")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama's address")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="The Ollama model to run")
    parser.add_argument("--cases", type=int, default=3, help=f"1 to {MAX_CASES}")
    parser.add_argument("--max-turns", type=int, default=10, help="Most turns per episode")
    parser.add_argument("--max-tokens", type=int, default=512, help="Most tokens per reply")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> None:
    """Check Ollama, run the cases, print the summary."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    host = args.host.rstrip("/")
    try:
        with httpx.Client(timeout=30) as client:
            served = ollama_model(host, args.model, client)
        rows = run_trial(host, served, args.cases, args.max_turns, args.max_tokens)
    except (ValueError, ModelServerError, httpx.HTTPError) as exc:
        raise SystemExit(f"laptop trial stopped: {exc}") from None
    print(summary(rows, served))


if __name__ == "__main__":
    main()
