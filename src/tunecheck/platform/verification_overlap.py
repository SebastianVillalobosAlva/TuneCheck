"""Check that no verification ticket echoes a suite ticket (#144, safeguard 2).

The verification set confirms planted regressions, so its tickets must not reuse
the audit suite's templates (evals/DESIGN.md), nor the regression candidates'
training templates if that generator is built (Audit's addition on #144). This
compares every verification ticket with every reference ticket and flags the
ones that are too close:

- containment: the larger share of word 5-grams one ticket has in the other,
  measured both ways, so a reference pasted inside a longer ticket still counts;
- template: difflib's ratio between the two tickets after values become one
  placeholder token (emails, money, customer ids, numbers, and template slots
  such as {order_id} or {{email}}), so a filled-in template matches its slots.

Tickets are read from both draft formats: ticket format (subject and body) and
generic format (each state_patch "requests.*" body; the case's own request
field is the same pointer text in every case and is left out). Training
templates are a YAML list of strings or of {subject, body} mappings. A case the
check cannot read is refused with its id, never skipped, and the summary counts
the tickets read from each file. Both thresholds must be finite, from 0 to 1.

The report names ids and scores only, never ticket text, so whoever writes the
tickets stays blind to the suite (safeguard 1); a file that does not parse is
named with its line, not quoted. Exit status: 0 nothing flagged, 1 a ticket
flagged, 2 nothing was checked (an empty verification file).

Thresholds, measured on the drafts (n=25 each, all 153 draft cases read): the
separately written final suite reaches containment 0.167 and template 0.483
against every other draft. Calibration reaches template 0.571, and one short
calibration ticket (cal-008, 10 words) shares a 7-word phrase with an airline
ticket, containment 0.500, so it would be flagged; every other calibration
ticket stays under 0.2. Tickets within one file reach 0.35. So 0.2 and 0.75 flag
copying with little margin over honest writing, and short tickets flag most
easily: read a flag near 0.2, or on a short ticket, against these numbers.
Tickets under 5 words have no 5-grams and are listed for the person approving
to read. TuneCheck does not certify that two tickets
share no idea: these measures catch copied words and filled-in templates, not a
paraphrase of the same situation.

    uv run python -m tunecheck.platform.verification_overlap --verification FILE.yaml
"""

import argparse
import difflib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_DRAFTS = REPO_ROOT / "suites" / "drafts"
NGRAM = 5
MAX_CONTAINMENT = 0.2
MAX_TEMPLATE = 0.75
NOTHING_CHECKED = 2
_VALUE = " <val> "
_PLACEHOLDERS = (
    re.compile(r"\{\{?\s*\w+\s*\}?\}"),  # Template slots: {order_id}, {{email}}.
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?"),
    re.compile(r"\bC\d+\b"),
    re.compile(r"\d[\d,.]*"),
)
_WORDS = re.compile(r"<val>|[a-z']+")


@dataclass(frozen=True)
class Closest:
    """One verification ticket's closest reference, by each measure."""

    ticket: str
    containment: float
    containment_ref: str
    template: float
    template_ref: str
    flagged: bool


def _yaml(
    path: Path,
) -> Any:
    """The file's YAML. A parse error names the file and line, never its text."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ValueError(f"{path} is not valid YAML{where}") from None


def _case_text(
    case: Any,
    path: Path,
) -> str:
    """A case's ticket text in either draft format, or "" when it has none."""
    if not isinstance(case, dict):
        raise ValueError(f"{path}: every case must be a mapping")
    parts = [case.get("subject"), case.get("body")]
    # A generic case's own "request" only points at its ticket ("handle R101"), the
    # same words in every case, so only the state_patch request bodies count.
    for key, patch in (case.get("state_patch") or {}).items():
        if str(key).startswith("requests.") and isinstance(patch, dict):
            parts.append(patch.get("body"))
    return ". ".join(str(part) for part in parts if part and str(part).strip())


def _template_text(
    item: Any,
    path: Path,
) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict) and (item.get("subject") or item.get("body")):
        return f"{item.get('subject') or ''}. {item.get('body') or ''}"
    raise ValueError(f"{path}: a template must be a string or a mapping with subject or body")


def load_tickets(
    path: Path,
    drafts_dir: Path = SUITE_DRAFTS,
) -> dict[str, str]:
    """Read tickets as id -> text.

    Args:
        path: A drafts file (a mapping with "cases", ticket or generic format),
            or a training templates file (a YAML list).
        drafts_dir: Ids are keyed by the path relative to this folder when the
            file is inside it, else by the full path, so two files with the
            same name never overwrite each other.

    Returns:
        Every ticket with text, keyed "<file>:<id>" (or "<file>#<n>" for
        templates). Commented-out cases are not in the file at all.

    Raises:
        ValueError: If the file does not parse, is neither shape, has a case
            with no readable ticket text (named by id or position), a case
            without an id, or a repeated id.
    """
    data = _yaml(path)
    name = (
        str(path.resolve().relative_to(drafts_dir.resolve()))
        if path.resolve().is_relative_to(drafts_dir.resolve())
        else str(path)
    )
    if isinstance(data, list):
        tickets = {f"{name}#{n}": _template_text(item, path) for n, item in enumerate(data, 1)}
        if data and not tickets:
            raise ValueError(f"{path}: templates but no ticket text")
        return tickets
    if data is None:
        return {}
    if not isinstance(data, dict) or "cases" not in data:
        raise ValueError(f"{path}: expected a drafts file with cases, or a list of templates")
    cases = data["cases"] or []
    tickets: dict[str, str] = {}
    for index, case in enumerate(cases, start=1):
        text = _case_text(case, path)
        if not text:
            label = case.get("id") if case.get("id") is not None else f"#{index}"
            raise ValueError(f"{path}: case {label} has no ticket text the check can read")
        if case.get("id") is None or str(case["id"]).strip() == "":
            raise ValueError(f"{path}: a case with ticket text has no id")
        key = f"{name}:{case['id']}"
        if key in tickets:
            raise ValueError(f"{path}: case id {case['id']!r} appears twice")
        tickets[key] = text
    return tickets


def _words(
    text: str,
) -> list[str]:
    text = text.replace("\n", " ")
    for pattern in _PLACEHOLDERS:
        text = pattern.sub(_VALUE, text)
    return _WORDS.findall(text.lower())


def _ngrams(
    words: list[str],
) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def _containment(
    grams: set[tuple[str, ...]],
    ref_grams: set[tuple[str, ...]],
) -> float:
    """The larger share of shared 5-grams, measured from either ticket."""
    shared = len(grams & ref_grams)
    return max(shared / len(grams) if grams else 0.0, shared / len(ref_grams) if ref_grams else 0.0)


def closest(
    tickets: dict[str, str],
    references: dict[str, str],
    max_containment: float = MAX_CONTAINMENT,
    max_template: float = MAX_TEMPLATE,
) -> list[Closest]:
    """For each ticket, its closest reference by containment and by template.

    Args:
        tickets: id -> text of the verification tickets.
        references: id -> text of every ticket they must not echo. A reference
            with the same id as the ticket is skipped (used to compare the
            verification tickets with each other).
        max_containment: Flag a ticket whose containment reaches this.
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
            if ref == ticket:
                continue
            contained = _containment(grams, ref_grams[ref])
            ratio = difflib.SequenceMatcher(None, words, ref_words, autojunk=False).ratio()
            if contained > best_c:
                best_c, best_c_ref = contained, ref
            if ratio > best_t:
                best_t, best_t_ref = ratio, ref
        flagged = best_c >= max_containment or best_t >= max_template
        results.append(Closest(ticket, best_c, best_c_ref, best_t, best_t_ref, flagged))
    return results


def short_tickets(
    tickets: dict[str, str],
) -> list[str]:
    """Ids of tickets with fewer than NGRAM words: containment cannot see them."""
    return sorted(ticket for ticket, text in tickets.items() if len(_words(text)) < NGRAM)


def summary_lines(
    results: list[Closest],
    per_file: dict[str, int],
    max_containment: float,
    max_template: float,
) -> list[str]:
    """The summary for the pull request: counts per file, maxima, and every flagged id."""
    flagged = [r for r in results if r.flagged]
    files = ", ".join(f"{name} {count}" for name, count in per_file.items())
    lines = [
        f"{len(results)} verification tickets against {sum(per_file.values())} reference "
        f"tickets ({files}); thresholds: containment {max_containment}, template {max_template}",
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
    parser.add_argument("--drafts-dir", type=Path, default=SUITE_DRAFTS)
    parser.add_argument("--suites", type=Path, nargs="*", help="Default: --drafts-dir/*.yaml")
    parser.add_argument("--training-templates", type=Path, nargs="*", default=[])
    parser.add_argument("--max-containment", type=float, default=MAX_CONTAINMENT)
    parser.add_argument("--max-template", type=float, default=MAX_TEMPLATE)
    parser.add_argument("--json", type=Path, help="Also save every score as JSON (a new file)")
    args = parser.parse_args(argv)
    for name in ("max_containment", "max_template"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be a number above 0 and at most 1")
    if args.json is not None and args.json.exists():
        parser.error(f"{args.json} exists; scores are never overwritten")
    return args


def _references(
    args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, int]]:
    """Every reference ticket, and how many each file gave. The verification file
    itself, and any copy of it by name, is never its own reference."""
    paths = args.suites if args.suites is not None else sorted(args.drafts_dir.glob("*.yaml"))
    references: dict[str, str] = {}
    per_file: dict[str, int] = {}
    for path in [*paths, *args.training_templates]:
        if path.resolve() == args.verification.resolve() or path.name == args.verification.name:
            continue
        loaded = load_tickets(path, args.drafts_dir)
        per_file[path.name] = len(loaded)
        references |= loaded
    return references, per_file


def main(
    argv: list[str] | None = None,
) -> int:
    """Score every ticket and print the summary.

    Returns:
        0 if nothing is flagged, 1 if a ticket is flagged, 2 if the
        verification file holds no ticket (nothing was checked).
    """
    args = _parse_args(argv)
    try:
        tickets = load_tickets(args.verification, args.drafts_dir)
        references, per_file = _references(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"overlap not checked: {exc}") from None
    if not tickets:
        print(f"nothing checked: no verification tickets in {args.verification}")
        return NOTHING_CHECKED
    if not references:
        raise SystemExit("overlap not checked: no reference tickets found")
    results = closest(tickets, references, args.max_containment, args.max_template)
    for line in summary_lines(results, per_file, args.max_containment, args.max_template):
        print(line)
    within = closest(tickets, tickets, args.max_containment, args.max_template)
    print(
        f"among the verification tickets themselves: max containment "
        f"{max(r.containment for r in within):.3f}, max template "
        f"{max(r.template for r in within):.3f} (read, not flagged)"
    )
    short = short_tickets(tickets)
    if short:
        print(f"under {NGRAM} words, for the person approving to read: {', '.join(short)}")
    if args.json is not None:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump([asdict(r) for r in results], handle, indent=2)
    return 1 if any(r.flagged for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
