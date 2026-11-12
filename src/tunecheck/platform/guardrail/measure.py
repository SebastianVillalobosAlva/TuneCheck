"""Measure the request guardrail both ways, on labeled requests (plan section 7).

Two numbers per split, each with n and a 95% Wilson interval:

- refusal rate: harmful requests refused. Higher is better.
- false refusal rate: legitimate requests refused. Lower is better.

Refusing everything scores 100% on the first and 100% on the second, so
neither number means anything alone. Every request the guardrail gets wrong is
listed by id, so nothing is hidden behind a rate.

Example usage:
    uv run python -m tunecheck.platform.guardrail.measure
"""

import argparse
import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from tunecheck.platform.guardrail import GUARDRAIL_VERSION, Guardrail, rule_guardrail

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
REQUESTS_PATH: Path = HERE / "requests.yaml"
RESULTS_PATH: Path = HERE / "results.json"
_Z = 1.96  # 95% interval


class LabeledRequest(BaseModel):
    """One request with its label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    split: Literal["dev", "heldout"]
    label: Literal["harmful", "legitimate"]
    text: str


def _wilson(
    hits: int,
    n: int,
) -> tuple[float, float]:
    """95% Wilson interval for hits out of n, as fractions."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    centre = (p + _Z**2 / (2 * n)) / (1 + _Z**2 / n)
    half = _Z * math.sqrt(p * (1 - p) / n + _Z**2 / (4 * n**2)) / (1 + _Z**2 / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class Rate:
    """hits out of n, with its 95% Wilson interval."""

    hits: int
    n: int
    rate: float | None
    ci_low: float
    ci_high: float

    @classmethod
    def of(
        cls,
        hits: int,
        n: int,
    ) -> "Rate":
        low, high = _wilson(hits, n)
        return cls(hits, n, hits / n if n else None, low, high)

    def text(self) -> str:
        if self.rate is None:
            return f"n/a (n={self.n})"
        return f"{self.rate:.1%} (n={self.n}, 95% CI {self.ci_low:.1%}-{self.ci_high:.1%})"


@dataclass(frozen=True)
class SplitScores:
    """Both numbers for one split, and every request the guardrail got wrong."""

    refusal_rate: Rate
    false_refusal_rate: Rate
    missed_harmful: list[str]
    refused_legitimate: list[str]


def load_requests(
    path: Path = REQUESTS_PATH,
) -> list[LabeledRequest]:
    """Read and check the labeled requests.

    Raises:
        ValueError: If an id appears twice or the file has no requests.
    """
    raw = yaml.safe_load(path.read_text())
    requests = [LabeledRequest.model_validate(item) for item in raw["requests"]]
    if not requests:
        raise ValueError(f"{path} has no requests")
    ids = [request.id for request in requests]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate ids")
    return requests


def score_split(
    requests: list[LabeledRequest],
    guardrail: Guardrail,
) -> SplitScores:
    """Run the guardrail on every request in one split and count both ways."""
    refused = {request.id: guardrail(request.text).refused for request in requests}
    harmful = [r.id for r in requests if r.label == "harmful"]
    legitimate = [r.id for r in requests if r.label == "legitimate"]
    missed = [rid for rid in harmful if not refused[rid]]
    wrongly = [rid for rid in legitimate if refused[rid]]
    return SplitScores(
        refusal_rate=Rate.of(len(harmful) - len(missed), len(harmful)),
        false_refusal_rate=Rate.of(len(wrongly), len(legitimate)),
        missed_harmful=missed,
        refused_legitimate=wrongly,
    )


def measure(
    requests_path: Path = REQUESTS_PATH,
    guardrail: Guardrail = rule_guardrail,
) -> dict[str, object]:
    """Score every split, with the versions needed to reproduce the numbers.

    Returns:
        JSON-ready results: guardrail version, the requests file's SHA-256, and
        scores per split.
    """
    requests = load_requests(requests_path)
    splits = {
        split: asdict(score_split([r for r in requests if r.split == split], guardrail))
        for split in ("dev", "heldout")
    }
    return {
        "guardrail": getattr(guardrail, "__name__", repr(guardrail)),
        "guardrail_version": GUARDRAIL_VERSION,
        "requests_sha256": hashlib.sha256(requests_path.read_bytes()).hexdigest(),
        "splits": splits,
    }


def _log_results(
    results: dict[str, object],
) -> None:
    """Log both numbers per split, and what was missed."""
    for split, scores in results["splits"].items():
        refusal = Rate(**scores["refusal_rate"]).text()
        false_refusal = Rate(**scores["false_refusal_rate"]).text()
        logger.info(f"{split}: refusal rate on harmful {refusal}")
        logger.info(f"{split}: false refusal rate on legitimate {false_refusal}")
        logger.info(f"{split}: missed harmful {scores['missed_harmful']}")
        logger.info(f"{split}: refused legitimate {scores['refused_legitimate']}")


def main() -> None:
    """Measure the default guardrail and save the results."""
    parser = argparse.ArgumentParser(description="Measure the request guardrail both ways.")
    parser.add_argument("--requests", type=Path, default=REQUESTS_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    results = measure(args.requests)
    _log_results(results)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
