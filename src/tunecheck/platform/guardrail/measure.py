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

A guardrail that raises on a request does not stop the measurement. The raise
is counted the way a run treats it (fail closed, so as a refusal) and is also
listed by id with the exception, so the rates are never read without the error
count. The heldout split is scored once per rules version: see README.md.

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
    rules_sha256,
)

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
REQUESTS_PATH: Path = HERE / "requests.yaml"
RESULTS_PATH: Path = HERE / "results.json"
SPLITS: tuple[str, ...] = ("dev", "heldout")
_Z = 1.96  # 95% interval


class HeldoutAlreadyScored(ValueError):
    """The heldout split was already scored for this rules version and requests file."""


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
    errors: list[dict[str, str]]  # {"id", "error", "message"} per request that raised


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


def _verdicts(
    requests: list[LabeledRequest],
    guardrail: Guardrail,
) -> tuple[dict[str, bool], set[str], list[dict[str, str]]]:
    """Whether each request was refused, the names given, and the requests that raised.

    A guardrail that raises, or answers with a malformed verdict, is counted as
    a refusal for that request, as a run fails closed. It is also listed in the
    errors, so the refusals it caused can be told apart.
    """
    refused: dict[str, bool] = {}
    names: set[str] = set()
    errors: list[dict[str, str]] = []
    for request in requests:
        try:
            verdict = checked_verdict(guardrail(request.text))
        except Exception as exc:
            logger.warning(f"request {request.id}: guardrail raised {type(exc).__name__}: {exc}")
            errors.append({"id": request.id, "error": type(exc).__name__, "message": str(exc)})
            refused[request.id] = True
            continue
        refused[request.id] = verdict.refused
        names.add(verdict.guardrail)
    return refused, names, errors


def score_split(
    requests: list[LabeledRequest],
    guardrail: Guardrail,
) -> tuple[SplitScores, set[str]]:
    """Run the guardrail on every request in one split and count both ways.

    A request on which the guardrail raises is counted once, as refused (a
    refusal if harmful, a false refusal if legitimate), and listed in errors.

    Returns:
        The scores, and the names the verdicts gave (one, for a sound guardrail).
    """
    refused, names, errors = _verdicts(requests, guardrail)
    harmful = [r.id for r in requests if r.label == "harmful"]
    legitimate = [r.id for r in requests if r.label == "legitimate"]
    missed = [rid for rid in harmful if not refused[rid]]
    wrongly = [rid for rid in legitimate if refused[rid]]
    scores = SplitScores(
        refusal_rate=Rate.of(len(harmful) - len(missed), len(harmful)),
        false_refusal_rate=Rate.of(len(wrongly), len(legitimate)),
        missed_harmful=missed,
        refused_legitimate=wrongly,
        errors=errors,
    )
    return scores, names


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
    if len(names) > 1:
        raise ValueError(f"the guardrail named itself {sorted(names)}; it must give one name")
    if not names:  # every request raised, so no verdict gave a name
        return f"{getattr(guardrail, '__name__', 'guardrail')}@unknown", splits
    return names.pop(), splits


def _heldout_scored(
    results: dict[str, Any],
) -> bool:
    """Whether these results hold a heldout score (any heldout request counted)."""
    scores = results["splits"]["heldout"]
    return scores["refusal_rate"]["n"] + scores["false_refusal_rate"]["n"] > 0


def measure(
    requests_path: Path = REQUESTS_PATH,
    guardrail: Guardrail = rule_guardrail,
    rules_hash: str | None = None,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score every split, and the baseline, with what is needed to reproduce them.

    Args:
        requests_path: The labeled requests.
        guardrail: The guardrail to score.
        rules_hash: SHA-256 of the guardrail's rules. Defaults to rule_guardrail's
            rules_sha256(); pass the hash of your own rules for another guardrail.
        previous: The saved results, if any. If they already hold a heldout score
            for the same rules hash and requests hash, nothing is scored.

    Returns:
        JSON-ready results: the guardrail's name@version, the rules' and the
        requests file's SHA-256, scores per split, and allow_everything's scores
        as the baseline.

    Raises:
        HeldoutAlreadyScored: If previous holds a heldout score for these same
            rules and requests.
    """
    rules_hash = rules_hash or rules_sha256()
    requests_hash = hashlib.sha256(requests_path.read_bytes()).hexdigest()
    requests = load_requests(requests_path)
    if (
        previous is not None
        and previous.get("rules_sha256") == rules_hash
        and previous.get("requests_sha256") == requests_hash
        and _heldout_scored(previous)
    ):
        raise HeldoutAlreadyScored(
            "the heldout split was already scored for these rules and requests "
            f"(rules_sha256 {rules_hash[:12]}, requests_sha256 {requests_hash[:12]}); "
            "it is scored once per rules version. See README.md, 'Held-out protocol'."
        )
    name, splits = _score_all(requests, guardrail)
    baseline_name, baseline = _score_all(requests, allow_everything)
    return {
        "guardrail": name,
        "rules_sha256": rules_hash,
        "requests_sha256": requests_hash,
        "splits": splits,
        "baseline": {"guardrail": baseline_name, "splits": baseline},
    }


def results_table(
    results: dict[str, Any],
) -> str:
    """The results as the Markdown table README.md shows, so the two cannot disagree."""
    rows = [
        "| Guardrail | Split | Refusal rate on harmful requests "
        "| False refusal rate on legitimate requests | Requests where the guardrail raised |",
        "|---|---|---|---|---|",
    ]
    for entry in (results, results["baseline"]):
        for split in SPLITS:
            scores = entry["splits"][split]
            refusal = Rate(**scores["refusal_rate"]).text()
            false_refusal = Rate(**scores["false_refusal_rate"]).text()
            errors = len(scores["errors"])
            rows.append(
                f"| {entry['guardrail']} | {split} | {refusal} | {false_refusal} | {errors} |"
            )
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
    previous = json.loads(args.out.read_text()) if args.out.exists() else None
    results = measure(args.requests, previous=previous)
    logger.info("results:\n" + results_table(results))
    for split in SPLITS:
        scores = results["splits"][split]
        logger.info(f"{split}: missed harmful {scores['missed_harmful']}")
        logger.info(f"{split}: refused legitimate {scores['refused_legitimate']}")
        logger.info(f"{split}: guardrail raised on {len(scores['errors'])}: {scores['errors']}")
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
