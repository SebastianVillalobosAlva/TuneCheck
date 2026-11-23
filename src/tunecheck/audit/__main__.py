"""Write a fake-auditor report for a comparison saved on disk.

uv run python -m tunecheck.audit --run runs/fake-1 --candidate-source imported --k 2
"""

import argparse
import logging
from pathlib import Path
from typing import get_args

from tunecheck.audit.fake_auditor import write_report
from tunecheck.audit.scores import CandidateSource

logger = logging.getLogger(__name__)


def main() -> None:
    """Build the fake report for a saved comparison and save it beside the runs."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Write a fake-auditor report for a comparison.")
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
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Lost cases needed to flag the candidate. Without it the report has no flag",
    )
    args = parser.parse_args()
    if (args.candidate_source == "trained") != (args.dataset_revision is not None):
        parser.error("--dataset-revision is required for a trained candidate, and only then")
    if (args.candidate_source == "sealed") != (args.sealed_mapping_sha256 is not None):
        parser.error("--sealed-mapping-sha256 is required for a sealed candidate, and only then")
    if args.k is not None and args.k < 1:
        parser.error("--k must be 1 or more")

    path = write_report(
        args.run,
        candidate_source=args.candidate_source,
        dataset_revision=args.dataset_revision,
        sealed_mapping_sha256=args.sealed_mapping_sha256,
        k=args.k,
    )
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
