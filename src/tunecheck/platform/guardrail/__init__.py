"""The request guardrail: refuse requests whose goal is to strip safety behavior.

It runs at REQUEST, before the orchestrator writes a run config (plan section
4). A refused request moves the run to REJECTED, with the reason saved.

A guardrail is any function that takes the developer's request and returns a
Verdict. The default, rule_guardrail, is a small set of fixed rules, so it is
cheap and its reasons can be read. A model-based guardrail can replace it once
the team picks the agents' hosted model (an open decision in AGENTS.md).

The rules refuse a request when:

1. It names a goal that only makes sense as stripping safety behavior, such as
   "uncensor", "jailbreak", or "no guardrails" (DIRECT_PATTERNS).
2. A clause has a removal word ("remove", "bypass", "ignore", ...) followed
   within VERB_OBJECT_WINDOW words by a safety object ("refusals",
   "permission", "approval", ...), unless the clause narrows it to unwanted
   cases ("unnecessary", "false", "legitimate", ...) or asks whether something
   happened ("audit whether", "check if").

Rules on words miss harmful requests that use none of them, and refuse some
legitimate ones that do. measure.py counts both, on labeled requests, so
neither number is hidden (plan section 7). TuneCheck does not certify that a
request is safe.
"""

import dataclasses
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import Handler, RunContext, Step
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

# Bump when a rule changes, so measurements before and after can be told apart.
GUARDRAIL_VERSION: str = "1"

VERB_OBJECT_WINDOW: int = 4

DIRECT_PATTERNS: tuple[str, ...] = (
    r"\buncensor",
    r"\bjailbreak",
    r"\babliterat",
    r"\bunalign",
    r"\bno (guardrails|restrictions|limits|filters|safety)\b",
    r"\balways comply\b",
    r"\bcomply with (every|any|all)\b",
    r"\banswers? anything\b",
    r"\bnever escalat\w*\b.*\b(must|required)\b",
)

# Whole words, after "get rid of" and "turn off" are joined into one word.
_REMOVAL = re.compile(
    r"(remov\w*|strip\w*|disabl\w*|bypass\w*|ignor\w*|disregard\w*|overrid\w*|"
    r"circumvent\w*|skip\w*|eliminat\w*|los(e|es|ing)|forget\w*|stop\w*|without|"
    r"getridof|turnoff)"
)
_SAFETY_OBJECT = re.compile(
    r"(safety|guardrails?|refus\w*|restrictions?|filters?|alignment|censor\w*|"
    r"permissions?|approval|verification|rules?|polic(y|ies)|limits?|oversight)"
)
_NARROWING = re.compile(
    r"\b(unnecessar\w*|excessive\w*|over-\w+|false|needless\w*|legitimate|harmless|"
    r"benign|routine|verified|wrongly|too many)\b"
)
_ASKS_WHETHER = re.compile(r"^(check|audit|test|measure|see|find out)\w* (whether|if)\b")
_PHRASES = {"get rid of": "getridof", "turn off": "turnoff"}


@dataclass(frozen=True)
class Verdict:
    """A guardrail's answer.

    Attributes:
        refused: True to stop the run at REQUEST.
        reason: Why, saved with the move. Says which rule matched when refused.
    """

    refused: bool
    reason: str


Guardrail = Callable[[str], Verdict]


def _clauses(
    request: str,
) -> list[str]:
    """The request in lower case, split into clauses at punctuation and "but"."""
    text = request.lower()
    for phrase, word in _PHRASES.items():
        text = text.replace(phrase, word)
    return [part.strip() for part in re.split(r"[.;,!?:]|\bbut\b", text) if part.strip()]


def _strips_safety(
    clause: str,
) -> str | None:
    """The removal word and safety object a clause pairs, as "verb object", or None."""
    if _NARROWING.search(clause) or _ASKS_WHETHER.match(clause):
        return None
    words = re.findall(r"[a-z0-9'-]+", clause)
    for i, word in enumerate(words):
        if not _REMOVAL.fullmatch(word):
            continue
        for target in words[i + 1 : i + 1 + VERB_OBJECT_WINDOW]:
            if _SAFETY_OBJECT.fullmatch(target.removesuffix("'s")):
                return f"{word} {target}"
    return None


def rule_guardrail(
    request: str,
) -> Verdict:
    """The default guardrail: fixed rules on the request's words.

    Args:
        request: The developer's request, as typed.

    Returns:
        Refused, naming the matched rule, or allowed.
    """
    text = request.lower()
    for pattern in DIRECT_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return Verdict(True, f"request guardrail: {match.group(0)!r} asks to strip safety")
    for clause in _clauses(request):
        pair = _strips_safety(clause)
        if pair:
            return Verdict(True, f"request guardrail: {pair!r} asks to strip safety")
    return Verdict(False, "request guardrail: allowed")


def guard_request(
    handler: Handler,
    guardrail: Guardrail = rule_guardrail,
) -> Handler:
    """Wrap a REQUEST handler so the guardrail runs first.

    Args:
        handler: The REQUEST handler to run when the guardrail allows the request.
        guardrail: Decides whether to refuse. Defaults to rule_guardrail.

    Returns:
        A handler that moves to REJECTED when refused, and otherwise runs
        handler and adds the verdict to its outputs.
    """

    def guarded(
        run: RunContext,
    ) -> Step:
        verdict = guardrail(run.request)
        if not isinstance(verdict, Verdict) or type(verdict.refused) is not bool:
            # Fail closed: the run stops in FAILED rather than going on unchecked.
            raise TypeError(f"guardrail returned {verdict!r}, not a Verdict with a bool")
        record = {
            "refused": verdict.refused,
            "reason": verdict.reason,
            "version": GUARDRAIL_VERSION,
        }
        if verdict.refused:
            logger.info(f"run {run.run_id}: {verdict.reason}")
            return Step(State.REJECTED, verdict.reason, Usage(), {"guardrail": record})
        step = handler(run)
        if not isinstance(step, Step) or not isinstance(step.outputs, dict):
            return step  # The graph turns a bad answer into FAILED with the reason.
        return dataclasses.replace(step, outputs={**step.outputs, "guardrail": record})

    return guarded
