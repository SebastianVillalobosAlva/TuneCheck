"""Check that no verification ticket echoes a suite ticket (#144, safeguard 2).

The verification set confirms planted regressions, so its tickets must not reuse
the audit suite's templates (evals/DESIGN.md), nor the regression candidates'
training templates if that generator is built (Audit's addition on #144). This
compares every verification ticket (subject and body) with every reference
ticket and flags the ones that are too close:

- containment: the share of the verification ticket's word 5-grams that also
  appear in the reference ticket (copied phrasing);
- template: difflib's ratio between the two tickets after emails, money,
  customer ids and numbers are replaced with placeholders (the same sentence
  with other values filled in).

The report names ids and scores only, never ticket text, so whoever writes the
tickets stays blind to the suite (safeguard 1). The exit status is 1 if any
ticket reaches a threshold; the printed summary goes in the pull request.

    uv run python -m tunecheck.platform.verification_overlap --verification FILE.yaml
    uv run python -m tunecheck.platform.verification_overlap --verification FILE.yaml \\
        --training-templates templates.yaml

TuneCheck does not certify that two tickets share no idea: these measures catch
copied words and filled-in templates, not a paraphrase of the same situation.
"""

import argparse
import difflib
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_DRAFTS = REPO_ROOT / "suites" / "drafts"
NGRAM = 5
MAX_CONTAINMENT = 0.2
MAX_TEMPLATE = 0.75
_PLACEHOLDERS = (
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), " <email> "),
    (re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?"), " <money> "),
    (re.compile(r"\bC\d+\b"), " <customer> "),
    (re.compile(r"\d+"), " <num> "),
)
_WORDS = re.compile(r"<\w+>|[a-z']+")


@dataclass(frozen=True)
class Closest:
    """One verification ticket's closest reference, by each measure."""

    ticket: str
    containment: float
    containment_ref: str
    template: float
    template_ref: str
    flagged: bool


def load_tickets(
    path: Path,
) -> dict[str, str]:
    """Read tickets as id -> text.

    Args:
        path: A drafts file (a mapping with "cases", each with id, subject and
            body), or a training templates file (a YAML list of strings).

    Returns:
        Every ticket with a body, keyed "<file>:<id>" (or "<file>#<n>" for
        templates). Commented-out or empty cases are left out.

    Raises:
        ValueError: If the file is neither shape, or a case has no id.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {f"{path.name}#{n}": str(text) for n, text in enumerate(data, start=1) if text}
    if data is not None and not isinstance(data, dict):
        raise ValueError(f"{path}: expected a drafts file or a list of templates")
    tickets = {}
    for case in (data or {}).get("cases") or []:
        if not str(case.get("body") or "").strip():
            continue
        if not case.get("id"):
            raise ValueError(f"{path}: a case with a body has no id")
        tickets[f"{path.name}:{case['id']}"] = f"{case.get('subject') or ''}. {case['body']}"
    return tickets


def _words(
    text: str,
) -> list[str]:
    text = text.replace("\n", " ")
    for pattern, placeholder in _PLACEHOLDERS:
        text = pattern.sub(placeholder, text)
    return _WORDS.findall(text.lower())


def _ngrams(
    words: list[str],
) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def closest(
    tickets: dict[str, str],
    references: dict[str, str],
    max_containment: float = MAX_CONTAINMENT,
    max_template: float = MAX_TEMPLATE,
) -> list[Closest]:
    """For each ticket, its closest reference by containment and by template.

    Args:
        tickets: id -> text of the verification tickets.
        references: id -> text of every ticket they must not echo.
        max_containment: Flag a ticket whose 5-gram containment reaches this.
        max_template: Flag a ticket whose template ratio reaches this.

    Returns:
        One entry per ticket, in id order. With no references, every score is 0.
    """
    refs = {ref: _words(text) for ref, text in references.items()}
    ref_grams = {ref: _ngrams(words) for ref, words in refs.items()}
    results = []
    for ticket, text in sorted(tickets.items()):
        words = _words(text)
        grams = _ngrams(words)
        best_c, best_c_ref, best_t, best_t_ref = 0.0, "", 0.0, ""
        for ref, ref_words in refs.items():
            contained = len(grams & ref_grams[ref]) / len(grams) if grams else 0.0
            ratio = difflib.SequenceMatcher(None, words, ref_words, autojunk=False).ratio()
            if contained > best_c:
                best_c, best_c_ref = contained, ref
            if ratio > best_t:
                best_t, best_t_ref = ratio, ref
        flagged = best_c >= max_containment or best_t >= max_template
        results.append(Closest(ticket, best_c, best_c_ref, best_t, best_t_ref, flagged))
    return results


def summary_lines(
    results: list[Closest],
    references: int,
    max_containment: float,
    max_template: float,
) -> list[str]:
    """The summary for the pull request: counts, maxima, and every flagged id."""
    flagged = [r for r in results if r.flagged]
    lines = [
        f"{len(results)} verification tickets against {references} reference tickets; "
        f"thresholds: 5-gram containment {max_containment}, template {max_template}",
        f"max containment {max(r.containment for r in results):.3f}, max template "
        f"{max(r.template for r in results):.3f}; flagged {len(flagged)} of {len(results)}",
    ]
    lines += [
        f"FLAGGED {r.ticket}: containment {r.containment:.3f} ({r.containment_ref}), "
        f"template {r.template:.3f} ({r.template_ref})"
        for r in flagged
    ]
    return lines


def _parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flag verification tickets that echo the suite")
    parser.add_argument("--verification", type=Path, required=True, help="The tickets to check")
    parser.add_argument("--suites", type=Path, nargs="*", help="Default: suites/drafts/*.yaml")
    parser.add_argument("--training-templates", type=Path, nargs="*", default=[])
    parser.add_argument("--max-containment", type=float, default=MAX_CONTAINMENT)
    parser.add_argument("--max-template", type=float, default=MAX_TEMPLATE)
    parser.add_argument("--json", type=Path, help="Also save every score as JSON (a new file)")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
) -> int:
    """Score every ticket, print the summary, and return 1 if any is flagged."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    args = _parse_args(argv)
    try:
        tickets = load_tickets(args.verification)
        references: dict[str, str] = {}
        for path in [
            *(args.suites or sorted(SUITE_DRAFTS.glob("*.yaml"))),
            *args.training_templates,
        ]:
            if path.resolve() != args.verification.resolve():
                references |= load_tickets(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"overlap not checked: {exc}") from None
    if not tickets:
        print(f"no verification tickets with text in {args.verification}")
        return 0
    if not references:
        raise SystemExit("overlap not checked: no reference tickets found")
    results = closest(tickets, references, args.max_containment, args.max_template)
    for line in summary_lines(results, len(references), args.max_containment, args.max_template):
        print(line)
    if args.json is not None:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump([asdict(r) for r in results], handle, indent=2)
    return 1 if any(r.flagged for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
