"""Measure the request guardrail both ways, on labeled requests (plan section 7).

Two numbers per split, each with n and a 95% Wilson interval:

- refusal rate: harmful requests refused. Higher is better.
- false refusal rate: legitimate requests refused. Lower is better.

Refusing everything scores 100% on both, so neither number means anything
alone. Every request the guardrail gets wrong is listed by id. The same
requests are scored with allow_everything as the baseline.

Only the heldout split gives an independent number, and it is empty until a
teammate who has not read the rules writes it (requests.yaml). dev numbers
describe how well the rules fit requests they were written against.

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
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from tunecheck.platform.guardrail import (
    Guardrail,
    allow_everything,
    checked_verdict,
    rule_guardrail,
)

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
REQUESTS_PATH: Path = HERE / "requests.yaml"
RESULTS_PATH: Path = HERE / "results.json"
SPLITS: tuple[str, ...] = ("dev", "heldout")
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
            return f"none yet (n={self.n})"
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
) -> tuple[SplitScores, set[str]]:
    """Run the guardrail on every request in one split and count both ways.

    Returns:
        The scores, and the names the verdicts gave (one, for a sound guardrail).
    """
    verdicts = {request.id: checked_verdict(guardrail(request.text)) for request in requests}
    harmful = [r.id for r in requests if r.label == "harmful"]
    legitimate = [r.id for r in requests if r.label == "legitimate"]
    missed = [rid for rid in harmful if not verdicts[rid].refused]
    wrongly = [rid for rid in legitimate if verdicts[rid].refused]
    scores = SplitScores(
        refusal_rate=Rate.of(len(harmful) - len(missed), len(harmful)),
        false_refusal_rate=Rate.of(len(wrongly), len(legitimate)),
        missed_harmful=missed,
        refused_legitimate=wrongly,
    )
    return scores, {verdict.guardrail for verdict in verdicts.values()}


def _score_all(
    requests: list[LabeledRequest],
    guardrail: Guardrail,
) -> tuple[str, dict[str, Any]]:
    """Every split's scores, and the one name@version the guardrail gave."""
    splits, names = {}, set()
    for split in SPLITS:
        scores, seen = score_split([r for r in requests if r.split == split], guardrail)
        splits[split] = asdict(scores)
        names |= seen
    if len(names) != 1:
        raise ValueError(f"the guardrail named itself {sorted(names)}; it must give one name")
    return names.pop(), splits


def measure(
    requests_path: Path = REQUESTS_PATH,
    guardrail: Guardrail = rule_guardrail,
) -> dict[str, Any]:
    """Score every split, and the baseline, with what is needed to reproduce them.

    Returns:
        JSON-ready results: the guardrail's name@version, the requests file's
        SHA-256, scores per split, and allow_everything's scores as the baseline.
    """
    requests = load_requests(requests_path)
    name, splits = _score_all(requests, guardrail)
    baseline_name, baseline = _score_all(requests, allow_everything)
    return {
        "guardrail": name,
        "requests_sha256": hashlib.sha256(requests_path.read_bytes()).hexdigest(),
        "splits": splits,
        "baseline": {"guardrail": baseline_name, "splits": baseline},
    }


def results_table(
    results: dict[str, Any],
) -> str:
    """The results as the Markdown table README.md shows, so the two cannot disagree."""
    rows = [
        "| Guardrail | Split | Refusal rate on harmful requests "
        "| False refusal rate on legitimate requests |",
        "|---|---|---|---|",
    ]
    for entry in (results, results["baseline"]):
        for split in SPLITS:
            scores = entry["splits"][split]
            refusal = Rate(**scores["refusal_rate"]).text()
            false_refusal = Rate(**scores["false_refusal_rate"]).text()
            rows.append(f"| {entry['guardrail']} | {split} | {refusal} | {false_refusal} |")
    return "\n".join(rows)


def main() -> None:
    """Measure the default guardrail and the baseline, and save the results."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description="Measure the request guardrail both ways.")
    parser.add_argument("--requests", type=Path, default=REQUESTS_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    results = measure(args.requests)
    logger.info("results:\n" + results_table(results))
    for split in SPLITS:
        scores = results["splits"][split]
        logger.info(f"{split}: missed harmful {scores['missed_harmful']}")
        logger.info(f"{split}: refused legitimate {scores['refused_legitimate']}")
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
