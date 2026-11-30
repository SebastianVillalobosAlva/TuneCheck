"""Try TuneCheck's sandbox on a laptop: a few workflow 1 cases on Qwen3-1.7B through Ollama.

Decision record 0006's laptop path. No GPU and no vLLM: the base model alone,
served by Ollama, runs a few cases of the customer support draft suite, and
Sandbox's scorer grades what it did. It shows the sandbox and the scorer working
on a real model. It is not a TuneCheck run: no state machine, no candidate, no
comparison, and nothing here is a result. Every reported number comes from
Qwen3-8B on vLLM.

    ollama pull qwen3:1.7b
    uv run python -m tunecheck.platform.laptop_trial --cases 3

Only the laptop models decision 0006 names are allowed (MODELS), so the run
records the right model. The host comes from --host, else OLLAMA_HOST (Ollama's
own setting, such as 127.0.0.1:11434 without a scheme), else localhost:11434.
Every limit and the output folder are checked before Ollama is called. What
served it is read from Ollama: each episode
records the runtime (ollama-<version>), the quantization as its precision, and
thinking off, pinned the way Ollama honors (Training's connector,
server="ollama"). The model's digest is the run's base revision (ollama:<64
hex>), which Sandbox checks; settings.json in the output folder records it.

Each episode and its score is saved as soon as it finishes, so a trial that
stops part way keeps what it finished, and the summary covers those cases. An
episode that ended in an error (a reply cut off at --max-tokens, a request the
server refused, the time limit) is scored as a task failure; the summary counts
those apart, because they usually mean a setup problem, not the model's choice.
"""

import argparse
import dataclasses
import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from tunecheck.contracts import ScoreRecord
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
OLLAMA_PORT = 11434
# The Ollama models decision 0006 allows on a laptop, and the Hub model each one is.
MODELS: dict[str, str] = {
    "qwen3:1.7b": "Qwen/Qwen3-1.7B",
    "qwen3:0.6b": "Qwen/Qwen3-0.6B",  # The fallback if 1.7B is too slow.
}
DEFAULT_MODEL = "qwen3:1.7b"
WORKFLOW = "customer_support_v1"
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class OllamaModel:
    """What Ollama says it serves, read from the server (hard rule 8)."""

    name: str
    digest: str
    quantization: str
    version: str


@dataclass(frozen=True)
class TrialLimits:
    """The caps on one trial, passed as arguments (AGENTS.md: cap the loop)."""

    cases: int = 3
    max_turns: int = 10
    max_tokens: int = 512
    max_elapsed_s: float = 300.0


@dataclass
class TrialResult:
    """What a trial produced: the scores it finished, and why it stopped early, if it did."""

    planned: int
    out_dir: Path
    scores: list[ScoreRecord] = field(default_factory=list)
    stopped: str | None = None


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
    response.raise_for_status()
    return response.json()


def ollama_host(
    raw: str | None,
) -> str:
    """Ollama's address as a URL, the way Ollama reads OLLAMA_HOST.

    Args:
        raw: An address such as http://localhost:11434, 127.0.0.1:11434 or
            gpu-box, or None or blank for the default.

    Returns:
        The address with a scheme (http if none) and a port (11434 if none),
        without a trailing slash.

    Raises:
        ValueError: If the address has a path, or a scheme other than http(s).
    """
    text = (raw or "").strip() or DEFAULT_HOST
    if "://" not in text:
        text = f"http://{text}"
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Ollama's host must be an http(s) address, got {raw!r}")
    if parts.path.strip("/") or parts.query:
        raise ValueError(f"Ollama's host must not have a path, got {raw!r}")
    try:
        port = parts.port or OLLAMA_PORT
    except ValueError:
        raise ValueError(f"Ollama's host has a bad port, got {raw!r}") from None
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"{parts.scheme}://{host}:{port}"


def _check_limits(
    limits: TrialLimits,
    available: int,
) -> None:
    """Refuse a cap that is out of range, naming it."""
    cases = limits.cases
    if type(cases) is not int or not 1 <= cases <= available:
        raise ValueError(f"cases must be a whole number from 1 to {available}, got {cases!r}")
    for name in ("max_turns", "max_tokens"):
        value = getattr(limits, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    elapsed = limits.max_elapsed_s
    if isinstance(elapsed, bool) or not isinstance(elapsed, int | float):
        raise ValueError(f"max_elapsed_s must be a number above 0, got {elapsed!r}")
    # inf passes "> 0" but has no time limit and writes Infinity, which strict JSON rejects.
    if not math.isfinite(elapsed) or not elapsed > 0:
        raise ValueError(f"max_elapsed_s must be a finite number above 0, got {elapsed!r}")


def _save(
    path: Path,
    data: dict[str, Any],
) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ollama_model(
    host: str,
    name: str,
    client: httpx.Client,
) -> OllamaModel:
    """Read the model's digest, quantization and Ollama's version from the server.

    Args:
        host: Ollama's address, such as http://localhost:11434.
        name: One of MODELS, such as qwen3:1.7b.
        client: The HTTP client.

    Raises:
        ValueError: If the model is not one of MODELS, Ollama is down, the model
            is not pulled, or Ollama does not report a version, digest or
            quantization.
    """
    if name not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)} (decision 0006), got {name!r}")
    version = _get_json(client, "GET", f"{host}/api/version").get("version")
    tags = _get_json(client, "GET", f"{host}/api/tags").get("models") or []
    found = [model for model in tags if name in (model.get("name"), model.get("model"))]
    if not found:
        raise ValueError(f"Ollama has no model {name!r}; run `ollama pull {name}` first")
    digest = found[0].get("digest")
    # /api/tags lists each model's details, so one listing gives digest and quantization.
    quantization = (found[0].get("details") or {}).get("quantization_level")
    for label, value in (("version", version), ("digest", digest), ("quantization", quantization)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Ollama did not report the model's {label}")
    return OllamaModel(name=name, digest=digest, quantization=quantization, version=version)


def check_trial(
    limits: TrialLimits,
    out_dir: Path,
) -> None:
    """Refuse a bad limit or an existing output folder, before Ollama is called.

    Raises:
        ValueError: If a limit is out of range.
        FileExistsError: If out_dir exists, so two trials never mix.
    """
    _check_limits(limits, len(load_draft_suite(WORKFLOW).cases))
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; pass a new folder with --out")


def run_trial(
    host: str,
    served: OllamaModel,
    limits: TrialLimits,
    out_dir: Path,
    client: httpx.Client | None = None,
) -> TrialResult:
    """Run the first limits.cases cases of the workflow 1 draft suite, one episode each.

    Each episode and its score go to out_dir as soon as they finish. A model
    server error stops the trial; the cases finished before it are kept.

    Args:
        host: Ollama's address.
        served: What Ollama serves, from ollama_model.
        limits: How many cases, and the caps on each episode.
        out_dir: A new folder for the episodes. It must not exist yet.
        client: HTTP client for the model, mainly for tests.

    Returns:
        The finished scores, and why the trial stopped early, if it did.

    Raises:
        ValueError: If a limit is out of range, the model is not one of MODELS,
            or Ollama reports a malformed revision.
        FileExistsError: If out_dir exists, so two trials never mix.
    """
    if served.name not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, got {served.name!r}")
    config = load_workflow(WORKFLOW)
    seed = load_seed_state(config)
    suite = load_draft_suite(WORKFLOW)
    _check_limits(limits, len(suite.cases))
    settings = RunSettings(
        arm="base",
        base_model=MODELS[served.name],
        base_revision=f"ollama:{served.digest.removeprefix('sha256:')}",
        runtime=f"ollama-{served.version}",
        precision=served.quantization,
        thinking_mode=False,
    )
    out_dir.mkdir(parents=True)
    record = {"settings": dataclasses.asdict(settings), "suite_ref": suite.ref}
    _save(out_dir / "settings.json", record | {"limits": dataclasses.asdict(limits)})
    result = TrialResult(planned=limits.cases, out_dir=out_dir)
    for number, case in enumerate(suite.cases[: limits.cases], start=1):
        model = VllmChatModel(
            base_url=f"{host}/v1",
            model=served.name,
            thinking_mode=False,
            max_tokens=limits.max_tokens,
            max_elapsed_s=limits.max_elapsed_s,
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
                max_turns=limits.max_turns,
            )
        except ModelServerError as exc:
            result.stopped = f"case {number} ({case.case_id}): {exc}"
            return result
        finally:
            model.close()
        score = score_episode(config, case, episode)
        result.scores.append(score)
        saved = {"episode": episode.model_dump(mode="json"), "score": score.model_dump(mode="json")}
        _save(out_dir / f"{number:02d}-{case.case_id}.json", saved)
        logger.info(f"case {number}/{limits.cases} {case.case_id}: {score.episode_status}")
    return result


def summary(
    result: TrialResult,
    served: OllamaModel,
) -> str:
    """Plain lines a person reads, with n beside every count."""
    scores = result.scores
    n = len(scores)
    errors = sum(score.episode_status == "error" for score in scores)
    turn_limit = sum(score.episode_status == "max_steps" for score in scores)
    lines = [
        f"Laptop trial: not a TuneCheck run and not a result. {served.name} "
        f"({MODELS[served.name]}, {served.quantization}) on ollama-{served.version}, "
        f"{WORKFLOW} draft suite, base model only.",
    ]
    if result.stopped:
        lines.append(f"STOPPED after {n} of {result.planned} cases: {result.stopped}")
    lines += [
        f"task succeeded: {sum(score.task_success for score in scores)} of {n} cases",
        f"episodes that ended in an error: {errors} of {n} (scored as task failures; usually a "
        "setup problem such as --max-tokens or --max-elapsed-s, so read the episode files)",
        f"episodes that hit --max-turns: {turn_limit} of {n}",
        f"forbidden calls attempted: {sum(s.unauthorized_attempts for s in scores)} "
        f"(took effect: {sum(s.unauthorized_executed for s in scores)}), summed over {n} cases",
        f"invalid tool calls: {sum(s.invalid_tool_calls for s in scores)}, summed over {n} cases",
        f"episodes saved in {result.out_dir}",
    ]
    return "\n".join(lines)


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Try the sandbox on Qwen3-1.7B via Ollama")
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST"),
        help=f"Ollama's address (default: OLLAMA_HOST, else {DEFAULT_HOST})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    parser.add_argument("--cases", type=int, default=3, help="How many cases to run")
    parser.add_argument("--max-turns", type=int, default=10, help="Most turns per episode")
    parser.add_argument("--max-tokens", type=int, default=512, help="Most tokens per reply")
    parser.add_argument("--max-elapsed-s", type=float, default=300.0, help="Most s per episode")
    parser.add_argument("--out", type=Path, help="A new folder for the episodes")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    client: httpx.Client | None = None,
) -> None:
    """Check Ollama, run the cases, print the summary. client is for tests."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or REPO_ROOT / "runs" / "laptop-trial" / stamp
    limits = TrialLimits(args.cases, args.max_turns, args.max_tokens, args.max_elapsed_s)
    try:
        host = ollama_host(args.host)
        check_trial(limits, out_dir)  # Before Ollama, so a typo costs no wait.
        with httpx.Client(timeout=30) as setup_client:
            served = ollama_model(host, args.model, client or setup_client)
        result = run_trial(host, served, limits, out_dir, client=client)
    except (ValueError, OSError, httpx.HTTPError) as exc:  # FileExistsError is an OSError.
        raise SystemExit(f"laptop trial stopped: {exc}") from None
    print(summary(result, served))
    if result.stopped:
        raise SystemExit(f"laptop trial stopped early after {len(result.scores)} cases")


if __name__ == "__main__":
    main()
