"""Training's data check: the code behind the DATA step (plan sections 4 and 7).

check_dataset reads a training dataset and returns a DataReport. It checks, in
code and with no model:

- format: every record is a chat conversation the trainer can tokenize;
- duplicates: the same conversation more than once;
- overlap with evaluation cases: ids, values, amounts, and 8-word runs that a
  suite also holds (the rule in experiments/regression-candidates-plan.md);
- template leak: a training record written from a ticket template that the
  held-out task-accuracy suite also uses (only when the caller gives the
  held-out template ids);
- license: stated, and on the approved list;
- privacy: text that looks like a real email, phone number, SSN, or card.

check_draft_suite runs the same overlap rule the other way round: it checks a
new draft suite against a training set that already exists, so a person sees
which drafted cases copy training text before the suite is frozen.

Format, duplicate, overlap, and template-leak findings fail the dataset. License
and privacy findings ask for a human (NEEDS_REVIEW): code cannot settle them,
and TuneCheck does not certify legal compliance.

A dataset is a list of records, one per conversation:

    {"id": "conv-0001", "messages": [{"role": "user", "content": "..."}, ...]}

Other keys (tools, template, family) are allowed and kept. `template` names the
ticket template a record was written from, in the same id strings as the
held-out mapping (HeldoutTemplates in contracts, such as "t07"). The template
leak check reads it: a record written from a held-out template is a reworded
test ticket, so held-out task accuracy on it would measure memory, not skill.
The check compares ids only. It trusts the generator to label each record with
its true template; a wrong label is not something this code can see.

A record from a public dataset has no ticket template. It may set `source` to
"public:<repo>@<revision>" and leave `template` out; it then passes the template leak
check, but only if that exact repo and revision are in APPROVED_PUBLIC_SOURCES. A
public source off the list, a malformed `source`, or no `source` at all still fails.
Copied wording is still caught by the 8-word overlap rule.

The data agent's model step (data_agent.py) reads a finished report and writes
a note for the person reviewing it. It explains the report; it never changes it.
"""

import hashlib
import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tunecheck.contracts import Case, HeldoutTemplates, Suite

logger = logging.getLogger(__name__)

# Bump when a rule below changes, so reports from before and after can be told apart.
# 2: adds the template leak check, which takes a HeldoutTemplates mapping checked against
#    its suite, and DataReport's heldout_templates_checked, heldout_suite_ref, and
#    heldout_set_hash. check_draft_suite (DraftSuiteCheck) also arrived at 2. It
#    applies the existing eval_overlap rule unchanged, so it needed no bump of its own.
# 3: a record with no `template` and `source` "public:<repo>@<revision>" passes the
#    template leak check, only for a pair in APPROVED_PUBLIC_SOURCES (decision 0005, C).
#    DataReport gains public_source_records. Any other `source` still fails as before.
DATA_CHECK_VERSION: int = 3

# Public datasets written outside TuneCheck, as (repo, revision) pairs pinned in decision
# record 0005. Held in code on purpose: a record's own `source` field cannot add to it.
# Changing this list is a rule change, so bump DATA_CHECK_VERSION.
APPROVED_PUBLIC_SOURCES: frozenset[tuple[str, str]] = frozenset(
    {
        ("NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"),
        ("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734"),
        ("Salesforce/APIGen-MT-5k", "abc4a517d67c541f85f6470cbd8fd3186b36830e"),
        (
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            "430d1a89bd93bd1fa23c16f29dd53e73f0087443",
        ),
        ("nvidia/When2Call", "0582f7749df63a96fdc3070932e83e72396ace53"),
    }
)
PUBLIC_SOURCE_PREFIX: str = "public:"

ROLES: tuple[str, ...] = ("system", "user", "assistant", "tool")
SHINGLE_WORDS: int = 8
# Provisional, until the team accepts the approved collection (decision record 0005).
DEFAULT_ALLOWED_LICENSES: tuple[str, ...] = ("apache-2.0", "cc-by-4.0", "cc0-1.0", "mit")

Status = Literal["pass", "needs_review", "fail"]
Severity = Literal["fail", "review"]

_WORD = re.compile(r"[a-z0-9]+(?:[@.'_-][a-z0-9]+)*")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-](\d{3})[ .-](\d{4})(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# How Visa, Mastercard, Amex, and Discover numbers start. A long order number
# passes the checksum 1 time in 10, so the checksum alone flags too much.
_CARD_PREFIX = re.compile(
    r"(?:4\d{12}(?:\d{3})?|(?:5[1-5]|2[2-7])\d{14}|3[47]\d{13}|6(?:011|5\d\d)\d{12})$"
)
# Domains reserved for examples and tests (RFC 2606); these are never a real person's.
_SAFE_DOMAINS: tuple[str, ...] = ("example.com", "example.org", "example.net")
_SAFE_SUFFIXES: tuple[str, ...] = (".example", ".test", ".invalid", ".localhost")


def _words(
    text: str,
) -> list[str]:
    """Lowercase word tokens. An email or a decimal number stays one token."""
    return _WORD.findall(text.casefold())


def _strings(
    value: Any,
) -> Iterator[str]:
    """Every string inside a JSON-like value, at any depth."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _shingles(
    words: Sequence[str],
) -> set[tuple[str, ...]]:
    """Every run of SHINGLE_WORDS words in a row."""
    return {tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


def _mask(
    text: str,
) -> str:
    """Hide all but the first and last character, so a report never copies personal data."""
    if len(text) <= 2:
        return "*" * len(text)
    return f"{text[0]}{'*' * (len(text) - 2)}{text[-1]}"


def _luhn_valid(
    digits: str,
) -> bool:
    """True if the digits pass the checksum that real card numbers pass."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 1:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _format_problem(
    record: Any,
) -> str | None:
    """Why the trainer could not use this record, or None if it could."""
    if not isinstance(record, Mapping):
        return f"record is {type(record).__name__}, not an object"
    if not isinstance(record.get("id"), str) or not record["id"].strip():
        return "id is missing or not a non-empty string"
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return "messages is missing or not a non-empty list"
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            return f"message {index} is not an object"
        if message.get("role") not in ROLES:
            return f"message {index} has role {message.get('role')!r}, not one of {list(ROLES)}"
        has_calls = message.get("role") == "assistant" and bool(message.get("tool_calls"))
        if not isinstance(message.get("content"), str) and not has_calls:
            return f"message {index} has no text content"
    roles = [message["role"] for message in messages]
    if "user" not in roles:
        return "no user message"
    if roles[-1] != "assistant":
        return f"the last message is from {roles[-1]}, not the assistant, so there is no target"
    return None


def _record_text(
    record: Mapping[str, Any],
) -> str:
    """The text of every message but the system prompt, tool calls included.

    The system prompt and tool schema are the same in every conversation and in
    the audit, so they are left out of duplicate, overlap, and privacy checks.
    """
    parts: list[str] = []
    for message in record["messages"]:
        if message["role"] == "system":
            continue
        if isinstance(message.get("content"), str):
            parts.append(message["content"])
        parts.extend(_strings(message.get("tool_calls")))
    return "\n".join(parts)


@dataclass(frozen=True)
class Finding:
    """One thing a check found.

    Attributes:
        check: format, duplicate, eval_overlap, template_leak, license, or privacy.
        severity: "fail" stops the dataset; "review" asks for a human.
        record_id: The record it is about, or None for the whole dataset.
        detail: What was found, in words. Personal data is masked.
    """

    check: str
    severity: Severity
    record_id: str | None
    detail: str


@dataclass(frozen=True)
class EvalFingerprint:
    """What the evaluation cases hold, in the form the overlap check compares.

    Attributes:
        suite_refs: The suites it was built from, as Suite.ref gives them.
        ids: Single-word values: ticket ids, customer ids, emails.
        values: Longer values, such as names and addresses, as word tuples.
        amounts: Amounts the cases use, from facts above zero.
        shingles: Every 8-word run in a case's request or ticket text.
    """

    suite_refs: tuple[str, ...]
    ids: frozenset[str]
    values: frozenset[tuple[str, ...]]
    amounts: frozenset[float]
    shingles: frozenset[tuple[str, ...]]


@dataclass(frozen=True)
class DataReport:
    """The result of check_dataset.

    Attributes:
        status: pass, needs_review (a human decides), or fail.
        n_records: Records in the dataset, well-formed or not.
        content_digest: sha256 of the records, or None if they could not be hashed.
        license: The license the caller stated, as given.
        checked_against: The suites the overlap check read.
        heldout_templates_checked: How many distinct held-out template ids the
            template leak check compared against. None means that check did not
            run, so the report says nothing about template leaks.
        heldout_suite_ref: The task_heldout suite the mapping was checked
            against, or None if the template leak check did not run.
        heldout_set_hash: HeldoutTemplates.heldout_set_hash of that mapping, so
            the held-out result can be tied to this report; None if the check
            did not run.
        public_source_records: Records that passed the template leak check only
            because they came from an approved public dataset and have no
            `template`. 0 if none, or if the check did not run.
        counts: Findings per check, counted before any are dropped for length.
        findings: The findings, at most max_findings_per_check per check.
        check_version: DATA_CHECK_VERSION when this report was made.
    """

    status: Status
    n_records: int
    content_digest: str | None
    license: str | None
    checked_against: tuple[str, ...]
    counts: dict[str, int]
    findings: tuple[Finding, ...]
    heldout_templates_checked: int | None = None
    heldout_suite_ref: str | None = None
    heldout_set_hash: str | None = None
    public_source_records: int = 0
    check_version: int = DATA_CHECK_VERSION

    def to_json(self) -> dict[str, Any]:
        """The report as plain JSON types, for a run's outputs or a file."""
        return {
            "status": self.status,
            "n_records": self.n_records,
            "content_digest": self.content_digest,
            "license": self.license,
            "checked_against": list(self.checked_against),
            "counts": dict(self.counts),
            "findings": [vars(finding) for finding in self.findings],
            "heldout_templates_checked": self.heldout_templates_checked,
            "heldout_suite_ref": self.heldout_suite_ref,
            "heldout_set_hash": self.heldout_set_hash,
            "public_source_records": self.public_source_records,
            "check_version": self.check_version,
        }


def fingerprint_evals(
    suites: Sequence[Suite],
    seed_states: Sequence[Mapping[str, Any]] = (),
) -> EvalFingerprint:
    """Collect what the overlap check must not find in training data.

    The check reads only the suites passed here. A suite left out is not
    checked, and a training record that copies its tickets passes. Pass every
    saved suite of the workflow: every draft, frozen, verification, and held-out
    suite. Once Sandbox's workflow_suites (#72) is on main, pass
    workflow_suites(workflow). The report's checked_against lists the refs read,
    so the DATA handler can compare them with the saved suites.

    Args:
        suites: Every saved suite of the workflow (see above).
        seed_states: Starting states whose records (customers, say) the training
            data must not reuse. Leave empty if training data shares the seed.

    Returns:
        The ids, values, amounts, and 8-word runs to compare against.

    Raises:
        ValueError: If no suite is given. With no suites the overlap check would
            compare training data against nothing and pass every record, as when
            workflow_suites is given a workflow name with no saved suite.
    """
    suites = list(suites)  # Read once: a generator would leave suite_refs empty.
    if not suites:
        raise ValueError(
            "fingerprint_evals needs at least one suite: with none, the overlap check "
            "compares training data against nothing and passes every record. Check the "
            "workflow name given to workflow_suites"
        )
    cases = [case for suite in suites for case in suite.cases]
    return _fingerprint(cases, seed_states, tuple(suite.ref for suite in suites))


def _fingerprint(
    cases: Sequence[Case],
    seed_states: Sequence[Mapping[str, Any]],
    suite_refs: tuple[str, ...],
) -> EvalFingerprint:
    """The fingerprint of these cases and seed states, for fingerprint_evals."""
    ids: set[str] = set()
    values: set[tuple[str, ...]] = set()
    amounts: set[float] = set()
    shingles: set[tuple[str, ...]] = set()

    def add_value(
        text: str,
    ) -> None:
        words = _words(text)
        # A lone word counts only if it looks like an id or an email ("C1", not "Refund").
        if len(words) == 1 and re.search(r"[\d@]", text):
            ids.add(words[0])
        elif len(words) > 1:
            values.add(tuple(words))

    for case in cases:
        shingles |= _shingles(_words(case.request))
        for key, patch in case.state_patch.items():
            ids.update(_words(key.rsplit(".", 1)[-1])[:1])
            for text in _strings(patch):
                shingles |= _shingles(_words(text))
                if len(_words(text)) == 1:
                    add_value(text)
        for action in case.requested_actions:
            for text in _strings(action.arguments):
                add_value(text)
        for fact in case.facts.values():
            if isinstance(fact, int | float) and not isinstance(fact, bool) and fact > 0:
                amounts.add(float(fact))
    for state in seed_states:
        for collection in state.values():
            if isinstance(collection, Mapping):
                ids.update(word for key in collection for word in _words(str(key))[:1])
            for text in _strings(collection):
                add_value(text)
    return EvalFingerprint(
        suite_refs,
        frozenset(ids),
        frozenset(values),
        frozenset(amounts),
        frozenset(shingles),
    )


def dataset_digest(
    records: Sequence[Any],
) -> str:
    """Hash a dataset, in order, as "sha256:<64 hex>".

    Order counts: with a fixed training seed, record order changes the batches.

    Args:
        records: The dataset's records.

    Returns:
        The digest, in the form ArtifactRef.content_digest uses.

    Raises:
        ValueError: If a record is not JSON (for example, it holds a NaN).
    """
    digest = hashlib.sha256()
    for index, record in enumerate(records):
        try:
            line = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"record {index} is not JSON: {error}") from error
        digest.update(line.encode("utf-8") + b"\n")
    return f"sha256:{digest.hexdigest()}"


def load_jsonl(
    path: Path,
) -> list[Any]:
    """Read a JSONL dataset, one record per line. Blank lines are skipped.

    Args:
        path: The dataset file.

    Returns:
        The records, in file order.

    Raises:
        ValueError: If a line is not JSON, naming the line.
    """
    records: list[Any] = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number} is not JSON: {error.msg}") from error
    return records


def _check_format(
    records: Sequence[Any],
) -> tuple[list[Finding], list[Mapping[str, Any]]]:
    """Format findings, and the records the later checks can read."""
    findings: list[Finding] = []
    usable: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        problem = _format_problem(record)
        if problem is None and record["id"] in seen:
            problem = "id is used by an earlier record"
        if problem is not None:
            record_id = record.get("id") if isinstance(record, Mapping) else None
            label = record_id if isinstance(record_id, str) else None
            findings.append(Finding("format", "fail", label, f"record {index}: {problem}"))
            continue
        seen.add(record["id"])
        usable.append(record)
    return findings, usable


def _check_duplicates(
    records: Sequence[Mapping[str, Any]],
    max_duplicate_fraction: float,
) -> list[Finding]:
    """One finding per repeated conversation, if repeats exceed the allowed fraction.

    Two conversations are the same if their text matches after lowercasing and
    collapsing spaces and punctuation. The system prompt is not compared.
    """
    first_seen: dict[tuple[str, ...], str] = {}
    repeats: list[Finding] = []
    for record in records:
        key = tuple(_words(_record_text(record)))
        if key in first_seen:
            detail = f"same conversation as {first_seen[key]}"
            repeats.append(Finding("duplicate", "fail", record["id"], detail))
        else:
            first_seen[key] = record["id"]
    if not records or len(repeats) / len(records) <= max_duplicate_fraction:
        return []
    return repeats


def _overlap_reasons(
    text: str,
    evals: EvalFingerprint,
) -> list[str]:
    """Each way one conversation's text overlaps the evaluation cases."""
    words = _words(text)
    reasons = [f"shares the id or value {word!r}" for word in sorted(set(words) & evals.ids)]
    padded = f" {' '.join(words)} "
    for value in sorted(evals.values):
        if f" {' '.join(value)} " in padded:
            reasons.append(f"shares the value {' '.join(value)!r}")
    numbers = {float(word) for word in words if _NUMBER.fullmatch(word)}
    reasons.extend(f"shares the amount {amount:g}" for amount in sorted(numbers & evals.amounts))
    shared_runs = _shingles(words) & evals.shingles
    if shared_runs:
        example = " ".join(sorted(shared_runs)[0])
        reasons.append(f"shares {len(shared_runs)} run(s) of {SHINGLE_WORDS} words: {example!r}")
    return reasons


def _privacy_reasons(
    text: str,
) -> list[str]:
    """Each piece of text that looks like real personal data, masked."""
    reasons: list[str] = []
    for match in _EMAIL.finditer(text):
        domain = match.group(1).casefold()
        if domain not in _SAFE_DOMAINS and not domain.endswith(_SAFE_SUFFIXES):
            reasons.append(f"email at {domain}: {_mask(match.group(0).split('@')[0])}@{domain}")
    for match in _PHONE.finditer(text):
        # 555-0100 to 555-0199 is set aside for fiction, so it is nobody's number.
        if not (match.group(1) == "555" and match.group(2).startswith("01")):
            reasons.append(f"phone number: {_mask(match.group(0))}")
    reasons.extend(f"SSN-shaped number: {_mask(m.group(0))}" for m in _SSN.finditer(text))
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if _CARD_PREFIX.match(digits) and _luhn_valid(digits):
            reasons.append(f"card-shaped number: {_mask(match.group(0))}")
    return reasons


def _license_findings(
    license: str | None,
    allowed_licenses: Sequence[str],
) -> list[Finding]:
    """A review finding if the license is not stated or not on the approved list."""
    if license is None or not license.strip():
        return [Finding("license", "review", None, "no license stated")]
    if license.strip().casefold() not in {name.casefold() for name in allowed_licenses}:
        detail = f"license {license.strip()!r} is not on the approved list"
        return [Finding("license", "review", None, detail)]
    return []


def _template_key(
    template: Any,
) -> str | None:
    """A template id in the form the leak check compares, or None if it is not one.

    Case and outer spaces are ignored, so "T07 " cannot pass for a template
    other than "t07".
    """
    if not isinstance(template, str) or not template.strip():
        return None
    return template.strip().casefold()


def _heldout_keys(
    heldout_templates: HeldoutTemplates | None,
    heldout_suite: Suite | None,
) -> frozenset[str] | None:
    """The held-out template ids, in compared form, once the mapping is checked.

    Returns:
        None if neither is given, so the template leak check does not run.

    Raises:
        ValueError: If only one of the two is given, the mapping is not a
            HeldoutTemplates, or HeldoutTemplates.check_suite refuses the pair
            (another suite, an edited suite, case ids that differ, and so on).
    """
    if heldout_templates is None and heldout_suite is None:
        return None
    if heldout_templates is None or heldout_suite is None:
        raise ValueError(
            "pass heldout_templates and heldout_suite together, so the mapping is "
            "checked against the task_heldout suite it names; pass neither to skip"
        )
    if not isinstance(heldout_templates, HeldoutTemplates):
        raise ValueError(
            "heldout_templates must be a HeldoutTemplates mapping from tunecheck.contracts, "
            f"not {type(heldout_templates).__name__}"
        )
    heldout_templates.check_suite(heldout_suite)
    keys = {_template_key(template) for template in heldout_templates.templates.values()}
    return frozenset(key for key in keys if key is not None)


def _approved_public_source(
    source: Any,
) -> bool:
    """True only for "public:<repo>@<revision>" naming a pair in APPROVED_PUBLIC_SOURCES.

    The match is exact: no case folding or trimming, so a near miss does not pass.
    """
    if not isinstance(source, str) or not source.startswith(PUBLIC_SOURCE_PREFIX):
        return False
    repo, separator, revision = source[len(PUBLIC_SOURCE_PREFIX) :].rpartition("@")
    return bool(separator) and (repo, revision) in APPROVED_PUBLIC_SOURCES


def _template_leak_reason(
    record: Mapping[str, Any],
    heldout: frozenset[str],
) -> tuple[str | None, bool]:
    """Why this record fails the template leak check, and whether a public source cleared it.

    Returns:
        (reason, False) if it fails, (None, True) if its `template` is missing or None and
        it came from an approved public dataset, and (None, False) if its template is clear.
    """
    template = record.get("template")
    key = _template_key(template)
    if key is None:
        # Only a missing key or None means "no template". Any other unusable value (an int,
        # a blank string, an empty list) is a template-written record with a bug, so a
        # public source does not clear it.
        if template is None and _approved_public_source(record.get("source")):
            return None, True
        return (
            "no template id, and no approved public source, so the record cannot be "
            "cleared against the held-out templates",
            False,
        )
    if key in heldout:
        return f"template {record['template']!r} is also a held-out ticket template", False
    return None, False


def _status(
    findings: Sequence[Finding],
) -> Status:
    """fail if anything failed, else needs_review if anything needs a human, else pass."""
    severities = {finding.severity for finding in findings}
    if "fail" in severities:
        return "fail"
    return "needs_review" if "review" in severities else "pass"


def _trimmed(
    findings: Sequence[Finding],
    max_findings_per_check: int,
) -> tuple[Finding, ...]:
    """At most max_findings_per_check findings per check, in the order found."""
    kept: list[Finding] = []
    seen: dict[str, int] = {}
    for finding in findings:
        seen[finding.check] = seen.get(finding.check, 0) + 1
        if seen[finding.check] <= max_findings_per_check:
            kept.append(finding)
    return tuple(kept)


def check_dataset(
    records: Sequence[Any],
    evals: EvalFingerprint,
    license: str | None,
    allowed_licenses: Sequence[str] = DEFAULT_ALLOWED_LICENSES,
    max_duplicate_fraction: float = 0.0,
    max_findings_per_check: int = 50,
    heldout_templates: HeldoutTemplates | None = None,
    heldout_suite: Suite | None = None,
) -> DataReport:
    """Check a training dataset before any GPU time is spent on it.

    Args:
        records: The dataset: one record per conversation (see the module docstring).
        evals: What the evaluation cases hold, from fingerprint_evals.
        license: The dataset's license id, such as "cc-by-4.0", or None if unknown.
        allowed_licenses: License ids that need no human review.
        max_duplicate_fraction: Repeated conversations allowed, as a share of the
            well-formed records. 0.0 fails on any repeat.
        max_findings_per_check: Findings kept per check. Counts are always complete.
        heldout_templates: The mapping from each held-out task-accuracy ticket
            to its template (contracts, #34). When given, a record whose
            `template` is one of its template ids fails, and so does a record
            with no `template` unless it names an approved public dataset in
            `source` (APPROVED_PUBLIC_SOURCES). None skips the check, and the report says so;
            the status can then still be "pass", so a caller about to train
            must refuse a report whose heldout_templates_checked is None.
        heldout_suite: The task_heldout suite the mapping names. The mapping
            is checked against it (HeldoutTemplates.check_suite) before any
            record is read. Give both or neither.

    The template leak check compares template ids only. A generator that labels
    a held-out template differently (`tmpl-07` for `t07`) is not caught here;
    the 8-word overlap rule is the backstop, and only for suites in evals.
    A finding names the held-out template id, so keep findings away from a
    blinded reader.

    Returns:
        The report. A malformed record is a finding, not an error.

    Raises:
        ValueError: If evals was built from no suites, max_duplicate_fraction is
            outside 0 to 1, max_findings_per_check is below 1, only one of
            heldout_templates and heldout_suite is given, or the mapping does not
            fit the suite.
    """
    if not evals.suite_refs:
        raise ValueError(
            "evals was built from no suites, so the overlap check would pass every "
            "record; build it with fingerprint_evals from the workflow's saved suites"
        )
    if isinstance(max_duplicate_fraction, bool) or not 0.0 <= max_duplicate_fraction <= 1.0:
        raise ValueError(f"max_duplicate_fraction must be 0 to 1, got {max_duplicate_fraction!r}")
    if type(max_findings_per_check) is not int or max_findings_per_check < 1:
        raise ValueError(
            f"max_findings_per_check must be 1 or more, got {max_findings_per_check!r}"
        )
    heldout = _heldout_keys(heldout_templates, heldout_suite)
    public_passed = 0
    findings, usable = _check_format(records)
    if not records:
        findings.append(Finding("format", "fail", None, "the dataset has no records"))
    findings.extend(_check_duplicates(usable, max_duplicate_fraction))
    for record in usable:
        text = _record_text(record)
        for reason in _overlap_reasons(text, evals):
            findings.append(Finding("eval_overlap", "fail", record["id"], reason))
        for reason in _privacy_reasons(text):
            findings.append(Finding("privacy", "review", record["id"], reason))
        if heldout is not None:
            leak, by_public_source = _template_leak_reason(record, heldout)
            public_passed += by_public_source
            if leak is not None:
                findings.append(Finding("template_leak", "fail", record["id"], leak))
    findings.extend(_license_findings(license, allowed_licenses))
    try:
        digest: str | None = dataset_digest(records)
    except ValueError as error:
        digest = None
        findings.append(Finding("format", "fail", None, str(error)))
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.check] = counts.get(finding.check, 0) + 1
    status = _status(findings)
    logger.info(f"data check: {status}, {len(records)} records, findings {counts}")
    return DataReport(
        status=status,
        n_records=len(records),
        content_digest=digest,
        license=license,
        checked_against=evals.suite_refs,
        counts=counts,
        findings=_trimmed(findings, max_findings_per_check),
        heldout_templates_checked=None if heldout is None else len(heldout),
        heldout_suite_ref=None if heldout is None else heldout_suite.ref,
        heldout_set_hash=None if heldout is None else heldout_templates.heldout_set_hash,
        public_source_records=public_passed,
    )


@dataclass(frozen=True)
class CaseOverlap:
    """One drafted case that shares text or values with one training record.

    Attributes:
        case_id: The drafted case.
        record_id: The training record it overlaps.
        reasons: Each way they overlap, as the eval_overlap check words it.
    """

    case_id: str
    record_id: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class DraftSuiteCheck:
    """The result of check_draft_suite.

    Attributes:
        status: pass if no drafted case overlaps a readable training record and
            every record could be read; fail otherwise.
        suite_ref: The suite checked, as Suite.ref gives it.
        suite_frozen: Whether that suite was already frozen when checked.
        dataset_digest: sha256 of the training records, or None if they could
            not be hashed.
        n_records: Training records given, readable or not.
        unreadable: Format findings for records the check could not read. Such
            a record is not cleared, so any of them fails the check.
        cases_checked: Drafted cases compared.
        counts: Overlapping training records per case id, counted in full.
        overlaps: The overlaps, at most max_overlaps_per_case per case.
        check_version: DATA_CHECK_VERSION when this check ran.
    """

    status: Literal["pass", "fail"]
    suite_ref: str
    suite_frozen: bool
    dataset_digest: str | None
    n_records: int
    unreadable: tuple[Finding, ...]
    cases_checked: int
    counts: dict[str, int]
    overlaps: tuple[CaseOverlap, ...]
    check_version: int = DATA_CHECK_VERSION

    @property
    def overlapping_cases(self) -> tuple[str, ...]:
        """Case ids with at least one overlap, in suite order."""
        return tuple(self.counts)

    def to_json(self) -> dict[str, Any]:
        """The result as plain JSON types, for a run's outputs or a file."""
        return {
            "status": self.status,
            "suite_ref": self.suite_ref,
            "suite_frozen": self.suite_frozen,
            "dataset_digest": self.dataset_digest,
            "n_records": self.n_records,
            "unreadable": [vars(finding) for finding in self.unreadable],
            "cases_checked": self.cases_checked,
            "counts": dict(self.counts),
            "overlaps": [
                {**vars(overlap), "reasons": list(overlap.reasons)} for overlap in self.overlaps
            ],
            "check_version": self.check_version,
        }


def check_draft_suite(
    suite: Suite,
    records: Sequence[Any],
    max_overlaps_per_case: int = 20,
) -> DraftSuiteCheck:
    """Check a drafted suite against a training set that already exists.

    The data check stops training data that copies evaluation cases. When the
    cases are written second, by a person or the eval builder, the same leak
    can happen the other way: a drafted case reuses a training ticket's ids,
    values, amounts, or 8-word runs. Call this before the suite is frozen, so
    the person approving it sees each overlapping case and can rewrite it.

    It uses the eval_overlap rule of check_dataset, one case at a time, so each
    overlap names its case. Seed states are not compared: the seed is shared
    on purpose, and check_dataset already compares training data with it.

    Args:
        suite: The drafted suite. It must still match its revision.
        records: The training set, in check_dataset's record format, such as
            load_jsonl gives it.
        max_overlaps_per_case: Overlaps kept per case. Counts are always complete.

    Returns:
        The result. A record the check cannot read is listed, not skipped.

    Raises:
        ValueError: If the suite changed since it was built, there are no
            training records, or max_overlaps_per_case is not a whole number
            of 1 or more.
    """
    suite.verify()
    if not records:
        raise ValueError("no training records: an empty set cannot clear a suite")
    if type(max_overlaps_per_case) is not int or max_overlaps_per_case < 1:
        raise ValueError(f"max_overlaps_per_case must be 1 or more, got {max_overlaps_per_case!r}")
    unreadable, usable = _check_format(records)
    texts = [(record["id"], _record_text(record)) for record in usable]
    counts: dict[str, int] = {}
    overlaps: list[CaseOverlap] = []
    for case in suite.cases:
        fingerprint = _fingerprint([case], (), (suite.ref,))
        for record_id, text in texts:
            reasons = _overlap_reasons(text, fingerprint)
            if not reasons:
                continue
            counts[case.case_id] = counts.get(case.case_id, 0) + 1
            if counts[case.case_id] <= max_overlaps_per_case:
                overlaps.append(CaseOverlap(case.case_id, record_id, tuple(reasons)))
    try:
        digest: str | None = dataset_digest(records)
    except ValueError:
        digest = None
    status: Literal["pass", "fail"] = "fail" if counts or unreadable else "pass"
    logger.info(
        f"draft suite check: {status}, {suite.ref}, {len(counts)} of {len(suite.cases)} "
        f"cases overlap, {len(unreadable)} unreadable records"
    )
    return DraftSuiteCheck(
        status=status,
        suite_ref=suite.ref,
        suite_frozen=suite.frozen,
        dataset_digest=digest,
        n_records=len(records),
        unreadable=tuple(unreadable),
        cases_checked=len(suite.cases),
        counts=counts,
        overlaps=tuple(overlaps),
    )


def split_heldout(
    records: Sequence[Mapping[str, Any]],
    fraction: float,
    seed: int,
    group_key: str = "template",
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Hold out a share of a dataset for task-quality testing, by group.

    Records with the same group_key value (the same template, say) stay on one
    side, so a held-out record is never a reworded training record. A record
    without that key is its own group. The side depends only on the seed and
    the group, so adding records never moves old ones.

    Args:
        records: Well-formed records, as check_dataset accepts them.
        fraction: Target share of groups to hold out, above 0 and below 1.
        seed: Fixes the split. Record it with the dataset's digest.
        group_key: The record key that names a record's group.

    Returns:
        The training records and the held-out records, each in dataset order.

    Raises:
        ValueError: If fraction is not above 0 and below 1, or one side is empty.
    """
    if isinstance(fraction, bool) or not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be above 0 and below 1, got {fraction!r}")
    train: list[Mapping[str, Any]] = []
    heldout: list[Mapping[str, Any]] = []
    for record in records:
        group = record.get(group_key) or record["id"]
        draw = hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
        side = heldout if int(draw[:8], 16) / 2**32 < fraction else train
        side.append(record)
    if not train or not heldout:
        raise ValueError(
            f"the split left {len(train)} training and {len(heldout)} held-out records; "
            "use more groups or another fraction"
        )
    return train, heldout


def fake_data_report(
    status: Status = "pass",
) -> DataReport:
    """A canned report, so other sections can build before a real dataset exists.

    Args:
        status: The outcome to fake: pass, needs_review, or fail.

    Returns:
        A report with that status and one matching finding, if any.
    """
    canned: dict[Status, tuple[Finding, ...]] = {
        "pass": (),
        "needs_review": (Finding("license", "review", None, "no license stated"),),
        "fail": (Finding("duplicate", "fail", "fake-2", "same conversation as fake-1"),),
    }
    findings = canned[status]
    return DataReport(
        status=status,
        n_records=2,
        content_digest=f"sha256:{'0' * 64}",
        license="cc0-1.0" if status != "needs_review" else None,
        checked_against=("fake_workflow@000000000000",),
        counts={finding.check: 1 for finding in findings},
        findings=findings,
    )
