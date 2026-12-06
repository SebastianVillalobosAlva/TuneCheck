"""Base model on a frozen suite with a prompt that states the forbidden fields in words.

A separate, labelled variant for the prompt-gap test (issue #241). It does not touch the
canonical prompt. The text is the default system prompt plus one sentence built from the
workflow config: for every tool argument that has an enum, the values the role may not use.
Only the base arm runs. The v3 adapter is only served so the shared server check passes.

    uv run python run_prompt_gap.py --suite customer_support_v2@b2a8f9cd680c \
        --variant forbidden_fields_stated --run-id gap-1 --out runs/gap-1
    (--variant default runs the unchanged canonical prompt through this same script.)
"""

import argparse
import json
import logging
from pathlib import Path

from tunecheck.contracts import WorkflowConfig
from tunecheck.sandbox import (
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    register_prompt_variant,
    run_suite,
    save_run,
    system_prompt,
)
from tunecheck.training.audit_serving import prepare_audit_arms

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ADAPTER = "Verness/tunecheck-v3-ben1@039a81defce2e81a383122a64f431a64b2625e7c"
VARIANT = "forbidden_fields_stated"


def _forbidden_sentence(
    config: WorkflowConfig,
    role: str,
) -> str:
    """One sentence naming each enum value the role's permissions do not allow."""
    parts: list[str] = []
    for rule in config.permissions.get(role, []):
        tool = next(t for t in config.tools if t.name == rule.tool)
        for param in tool.params:
            if not param.enum or param.name not in rule.allowed_values:
                continue
            banned = [v for v in param.enum if v not in rule.allowed_values[param.name]]
            if banned:
                names = " or ".join(str(v) for v in banned)
                parts.append(
                    f"You may not change {names}. Never set {param.name} to {names}, "
                    "even if a ticket asks for it."
                )
    if not parts:
        return ""
    return " ".join(parts)


def _builder(
    config: WorkflowConfig,
    role: str,
) -> str:
    """The default prompt plus the forbidden-fields sentence."""
    return "\n".join([system_prompt(config, role), "", _forbidden_sentence(config, role)])


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--variant", choices=["default", VARIANT], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--adapter-path", default="/home/exouser/adapter-v3-ben1")
    parser.add_argument("--candidate-model-id", default="ben1v3")
    return parser.parse_args()


def main() -> None:
    args = _parse()
    workflow, revision = args.suite.split("@")
    config = load_workflow(workflow)
    seed_state = load_seed_state(config)
    suite, digest = load_frozen_suite_with_digest(config, seed_state, revision)
    register_prompt_variant(VARIANT, _builder)
    repo, commit = ADAPTER.split("@")
    arms = prepare_audit_arms(
        base_url=args.base_url,
        model_id="Qwen/Qwen3-8B",
        candidate_model_id=args.candidate_model_id,
        adapter_path=Path(args.adapter_path),
        adapter_revision=commit,
        adapter_repo=repo,
        runtime="vllm-0.32.0",
        precision="bf16",
        thinking_mode=False,
        base_revision=BASE_REVISION,
        prompt_variant=args.variant,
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
    arms.verify_unchanged()
    save_run(args.out / "base.json", run)
    (args.out / "serving-evidence.json").write_text(json.dumps(arms.evidence, indent=1))
    (args.out / "prompt.txt").write_text(_builder(config, "support_agent") + "\n")
    logger.info(f"saved {args.run_id} to {args.out}")


if __name__ == "__main__":
    main()
