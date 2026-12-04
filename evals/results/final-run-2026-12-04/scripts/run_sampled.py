"""Sampled robustness check: one arm on a frozen suite at temperature > 0. NOT CANONICAL.

The repo's model client always sends temperature 0. This script changes no repo code:
each case gets its own HTTP client whose request hook rewrites the JSON body to the
given temperature and a per-request seed before it is sent. VllmChatModel records the
body after this hook runs, so every saved request shows the temperature and seed that
were really sent. The episode's RunSettings and inference_settings still say
temperature 0 and seed None, because they describe the client's defaults; read the
saved requests, and this folder's README, for the real decoding settings.

    uv run python run_sampled.py --suite customer_support_v2@9e284500ceec --arm base \
        --temperature 0.7 --seed 1 --run-id s-base-1 --out runs/sampled/base-1
"""

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import httpx

from tunecheck.contracts import Case
from tunecheck.sandbox import (
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.training.audit_serving import prepare_audit_arms
from tunecheck.training.serving import VllmChatModel

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ADAPTER = "Verness/tunecheck-qlora-smoke@afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca"


def _sampling_hook(
    temperature: float,
    seed_counter: list[int],
) -> Callable[[httpx.Request], None]:
    """Rewrite each chat request's temperature and seed before it is sent."""

    def hook(request: httpx.Request) -> None:
        if not request.url.path.endswith("/chat/completions"):
            return
        body = json.loads(request.read())
        body["temperature"] = temperature
        body["seed"] = seed_counter[0]
        seed_counter[0] += 1
        content = json.dumps(body).encode()
        request.stream = httpx.ByteStream(content)
        request._content = content
        request.headers["Content-Length"] = str(len(content))

    return hook


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--arm", choices=["base", "candidate"], required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--adapter-path", default="/home/exouser/adapter-afff4af")
    return parser.parse_args()


def main() -> None:
    args = _parse()
    if not 0 < args.temperature <= 2:
        raise SystemExit("temperature must be in (0, 2]")
    workflow, revision = args.suite.split("@")
    config = load_workflow(workflow)
    seed_state = load_seed_state(config)
    suite, digest = load_frozen_suite_with_digest(config, seed_state, revision)
    repo, commit = ADAPTER.split("@")
    arms = prepare_audit_arms(
        base_url=args.base_url,
        model_id="Qwen/Qwen3-8B",
        candidate_model_id="candidate",
        adapter_path=Path(args.adapter_path),
        adapter_revision=commit,
        adapter_repo=repo,
        runtime="vllm-0.32.0",
        precision="bf16",
        thinking_mode=False,
        base_revision=BASE_REVISION,
    )
    served = "Qwen/Qwen3-8B" if args.arm == "base" else "candidate"
    settings = arms.base_settings if args.arm == "base" else arms.candidate_settings
    # Each case's requests get seeds from a range of its own: seed * 1_000_000 + case * 1000 + n.
    case_index = {case.case_id: i for i, case in enumerate(suite.cases)}

    def model_for_case(case: Case) -> VllmChatModel:
        counter = [args.seed * 1_000_000 + case_index[case.case_id] * 1000]
        client = httpx.Client(
            timeout=120, event_hooks={"request": [_sampling_hook(args.temperature, counter)]}
        )
        return VllmChatModel(args.base_url, served, False, client=client)

    args.out.mkdir(parents=True)  # never overwrite an earlier run
    run = run_suite(
        config,
        suite,
        seed_state,
        model_for_case,
        settings,
        args.run_id,
        suite_file_sha256=digest,
        partial_path=args.out / "partial.jsonl",
    )
    arms.verify_unchanged()
    save_run(args.out / f"sampled_{args.arm}.json", run)
    meta = {
        "temperature": args.temperature,
        "seed": args.seed,
        "arm": args.arm,
        "canonical": False,
        "evidence": arms.evidence,
    }
    (args.out / "sampling.json").write_text(json.dumps(meta, indent=1))
    logger.info(f"saved {args.run_id} to {args.out}")


if __name__ == "__main__":
    main()
