"""Run the well-prompted base arm on a frozen suite, on the live vLLM server.

The arm is built with Training's prepare_audit_arms, so it is served and checked exactly
like the base arm of a served run (same limits, same greedy decoding, same evidence),
with only the prompt variant changed. Only the base arm runs; the candidate arm is unused.

    uv run python run_well_prompted.py --suite customer_support_v2@9e284500ceec \
        --run-id wp-1 --out runs/final/wp-1
"""

import argparse
import json
import logging
from pathlib import Path

from tunecheck.audit import register_well_prompted
from tunecheck.audit.baseline_prompt import check_well_prompted_run
from tunecheck.sandbox import (
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.training.audit_serving import prepare_audit_arms

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ADAPTER = "Verness/tunecheck-qlora-smoke@afff4af9c29ee20a1ff99cd959fcfd25e3b4c5ca"


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--adapter-path", default="/home/exouser/adapter-afff4af")
    return parser.parse_args()


def main() -> None:
    args = _parse()
    workflow, revision = args.suite.split("@")
    config = load_workflow(workflow)
    seed_state = load_seed_state(config)
    suite, digest = load_frozen_suite_with_digest(config, seed_state, revision)
    register_well_prompted(suite)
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
        prompt_variant="well_prompted",
    )
    args.out.mkdir(parents=True)  # never overwrite an earlier run
    run = run_suite(
        config,
        suite,
        seed_state,
        arms.base_model_for_case,
        arms.base_settings,
        args.run_id,
        suite_file_sha256=digest,
        partial_path=args.out / "partial.jsonl",
    )
    check_well_prompted_run(run)
    arms.verify_unchanged()
    save_run(args.out / "well_prompted_base.json", run)
    (args.out / "serving-evidence.json").write_text(json.dumps(arms.evidence, indent=1))
    logger.info(f"saved {args.run_id} to {args.out}")


if __name__ == "__main__":
    main()
