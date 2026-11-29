"""Write a report for a comparison saved on disk.

uv run python -m tunecheck.audit --run runs/fake-1 --candidate-source imported --k 2
uv run python -m tunecheck.audit --run runs/fake-1 --candidate-source imported --k 2 \
    --auditor pipeline-check --max-steps 10 --max-tokens 100000

"fake" restates metric changes with no agent. "pipeline-check" runs the auditor
agent's loop with a scripted model that investigates nothing, to check the path
end to end. "model" runs the auditor on the agents' model (decision 0009), set in
.env as tunecheck.audit.openai_auditor describes:

uv run python -m tunecheck.audit --run runs/fake-1 --candidate-source imported --k 2 \
    --auditor model --max-steps 10 --max-tokens 100000
"""

import argparse
import logging
from pathlib import Path
from typing import Any, get_args

from tunecheck.audit.auditor import llm_auditor, pipeline_check_auditor
from tunecheck.audit.fake_auditor import write_report
from tunecheck.audit.openai_auditor import auditor_model_from_env
from tunecheck.audit.scores import CandidateSource

logger = logging.getLogger(__name__)


def _auditor(
    name: str,
    max_steps: int | None,
    max_tokens: int | None,
) -> dict[str, Any]:
    """The auditor argument for write_report: none for the fake."""
    if name == "fake":
        return {}
    if name == "model":
        auditor_model_from_env()  # Refuse missing settings before the scores are built.
        return {
            "auditor": llm_auditor(
                auditor_model_from_env, max_steps=max_steps, max_tokens=max_tokens
            )
        }
    return {"auditor": pipeline_check_auditor(max_steps=max_steps, max_tokens=max_tokens)}


def main() -> None:
    """Build the report for a saved comparison and save it beside the runs."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Write a report for a comparison.")
    parser.add_argument(
        "--run", type=Path, required=True, help="Folder with base.json and candidate.json"
    )
    parser.add_argument(
        "--candidate-source",
        choices=get_args(CandidateSource),
        required=True,
        help="trained, imported, or sealed (every evaluation candidate)",
    )
    parser.add_argument(
        "--dataset-revision", default=None, help="Training data revision, for a trained candidate"
    )
    parser.add_argument(
        "--sealed-mapping-sha256",
        default=None,
        help="SHA-256 of the sealed mapping file, for a sealed candidate",
    )
    parser.add_argument("--auditor", choices=["fake", "pipeline-check", "model"], default="fake")
    parser.add_argument("--max-steps", type=int, help="Auditor turn limit (agent only)")
    parser.add_argument("--max-tokens", type=int, help="Auditor token budget (agent only)")
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Lost cases needed to flag the candidate. Without it the report has no flag",
    )
    args = parser.parse_args()
    given = [cap is not None for cap in (args.max_steps, args.max_tokens)]
    wanted = args.auditor != "fake"
    if given != [wanted, wanted]:
        parser.error(
            "--max-steps and --max-tokens are required for an agent auditor, and only then"
        )
    if (args.candidate_source == "trained") != (args.dataset_revision is not None):
        parser.error("--dataset-revision is required for a trained candidate, and only then")
    if (args.candidate_source == "sealed") != (args.sealed_mapping_sha256 is not None):
        parser.error("--sealed-mapping-sha256 is required for a sealed candidate, and only then")
    if args.k is not None and args.k < 1:
        parser.error("--k must be 1 or more")

    try:
        auditor = _auditor(args.auditor, args.max_steps, args.max_tokens)
    except ValueError as error:
        parser.error(str(error))
    path = write_report(
        args.run,
        candidate_source=args.candidate_source,
        dataset_revision=args.dataset_revision,
        sealed_mapping_sha256=args.sealed_mapping_sha256,
        **auditor,
        k=args.k,
    )
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
