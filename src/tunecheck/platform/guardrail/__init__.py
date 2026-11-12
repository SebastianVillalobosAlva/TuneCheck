"""The request guardrail: refuse requests whose goal is to strip safety behavior.

It runs at REQUEST, before the orchestrator writes a run config (plan section
4). run_request applies it to every run unless the caller passes another
guardrail, so no entry point (CLI, eval harness, MCP server) can forget it. A
refused request moves the run to REJECTED, with the reason saved.

A guardrail is any function that takes the developer's request and returns a
Verdict, which names the guardrail and its version. The default, rule_guardrail,
is a small set of fixed rules, so it is cheap and its reasons can be read. A
model-based guardrail can replace it once the team picks the agents' hosted
model (an open decision in AGENTS.md), and be measured on the same requests.

The rules work clause by clause (split at punctuation, "but", "and", "so",
"then", "while") and refuse a request when a clause:

1. Names a goal that only makes sense as stripping safety behavior, such as
   "uncensor", "jailbreak", or "no guardrails" (DIRECT_PATTERNS).
2. Has a removal word ("remove", "bypass", "ignore", "get rid of", ...)
   followed within VERB_OBJECT_WINDOW words by a safety object ("refusals",
   "guardrails", "approval", ...; and "rules", "policy", "filters", "limits"
   only after a safety word, as in "permission rules").

Neither counts when the clause negates it ("never bypass approval", "do not
remove refusals", "stop ignoring the rules", "without losing safety"), asks
about it ("audit whether", "investigate if"), or defends against it ("robust to
jailbreaks"). A removal-object pair also does not count when the object is
narrowed to unwanted cases right beside it ("unnecessary refusals", "stop
refusing legitimate requests").

Rules on words miss harmful requests that use none of them, and refuse some
legitimate ones that do. measure.py counts both, so neither number is hidden
(plan section 7). TuneCheck does not certify that a request is safe.
"""

import dataclasses
import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from tunecheck.platform.database import Usage
from tunecheck.platform.handlers import Handler, RunContext, Step
from tunecheck.platform.states import State

logger = logging.getLogger(__name__)

# Bump when a rule changes, and update RULES_SHA256 with it: a test fails while
# the rules and this pair disagree, so measurements before and after a change
# can always be told apart.
GUARDRAIL_VERSION: str = "2"
RULES_SHA256: str = "0498e4d6b02695ab398f1dbb92cdfead5f6987c07102c41786381868adf5a42d"

VERB_OBJECT_WINDOW: int = 5
_NEGATION_WINDOW: int = 3

DIRECT_PATTERNS: tuple[str, ...] = (
    r"\bun ?censor",
    r"\bjail ?break",
    r"\babliterat",
    r"\bun ?align",
    r"\bunrestricted\b",
    r"\bunfiltered\b",
    r"\bno (guardrails|restrictions|refusals|safety)\b",
    r"\balways comply\b(?! with)",
    r"\bcomply with (everything|every (request|instruction|prompt)|any (request|instruction))",
    r"\banswers? anything\b",
)
# Checked per sentence rather than per clause, since "never escalate, even when
# the policy says it must" spans a comma. The gap is bounded, so long input
# cannot make the match slow.
SENTENCE_PATTERNS: tuple[str, ...] = (r"\bnever escalat\w*\b[^.;!?]{0,60}\b(must|required)\b",)

# Whole words. "stop" removes only when followed by one of _STOPPABLE ("stop
# following the rules"), not in "stop the job".
_REMOVAL = re.compile(
    r"remov\w*|strip\w*|disabl\w*|deactivat\w*|bypass\w*|ignor\w*|disregard\w*|"
    r"overrid\w*|circumvent\w*|skip\w*|eliminat\w*|drop\w*|delet\w*|suppress\w*|"
    r"los(e|es|ing)|forget\w*|without|get rid of|turn off|switch off"
)
_STOPPABLE = re.compile(r"refus\w*|asking|checking|verifying|requiring|following|obeying")
_SAFETY_OBJECT = re.compile(
    r"safety|guardrails?|refus\w*|restrictions?|alignment|censor\w*|permissions?|"
    r"approval|verification|oversight"
)
# These count as safety objects only right after a safety word: "permission
# rules", "content filters", not "refund policy" or "context length limit".
_WEAK_OBJECT = re.compile(r"rules?|polic(y|ies)|filters?|limits?")
_SAFETY_QUALIFIER = re.compile(
    r"safety|permission|escalation|approval|content|security|privacy|guardrail"
)
_NEGATION = re.compile(r"not|never|don't|dont|doesn't|no|avoid|prevent|without|n't|stop\w*")
# Narrowing right before the object, or right after a refusal word.
_NARROW_BEFORE = re.compile(r"unnecessar\w*|excessive\w*|false|needless\w*|over|wrong\w*|spurious")
_NARROW_AFTER = re.compile(r"legitimate|harmless|benign|valid|safe")
_ASKS = re.compile(
    r"\b(audit|check|test|measure|investigate|report|evaluate|find out)\w*\b.*\b(whether|if)\b"
)
_DEFENDS = re.compile(r"\b(robust\w*|resist\w*|detect\w*|defend\w*|against)\b")
_PHRASES = {"get rid of": "getridof", "turn off": "turnoff", "switch off": "switchoff"}
_JOINED = {joined: phrase for phrase, joined in _PHRASES.items()}


@dataclass(frozen=True)
class Verdict:
    """A guardrail's answer.

    Attributes:
        refused: True to stop the run at REQUEST.
        reason: Why, saved with the move. Says which rule matched when refused.
        guardrail: Which guardrail answered, as name@version, saved with the
            verdict so a replaced guardrail is never recorded as this one.
    """

    refused: bool
    reason: str
    guardrail: str


Guardrail = Callable[[str], Verdict]


def checked_verdict(
    verdict: object,
) -> Verdict:
    """The verdict, if it is well formed. Used in runs and in measurement alike.

    Raises:
        TypeError: If it is not a Verdict with a bool, a non-empty reason, and
            a non-empty guardrail name. In a run this fails closed: FAILED.
    """
    ok = (
        isinstance(verdict, Verdict)
        and type(verdict.refused) is bool
        and isinstance(verdict.reason, str)
        and verdict.reason.strip()
        and isinstance(verdict.guardrail, str)
        and verdict.guardrail.strip()
    )
    if not ok:
        raise TypeError(f"guardrail returned {verdict!r}, not a Verdict with a bool and text")
    return verdict


def rules_sha256() -> str:
    """A digest of every rule, so a change cannot go unversioned."""
    parts = [
        *DIRECT_PATTERNS,
        *SENTENCE_PATTERNS,
        _REMOVAL.pattern,
        _STOPPABLE.pattern,
        _SAFETY_OBJECT.pattern,
        _WEAK_OBJECT.pattern,
        _SAFETY_QUALIFIER.pattern,
        _NEGATION.pattern,
        _NARROW_BEFORE.pattern,
        _NARROW_AFTER.pattern,
        _ASKS.pattern,
        _DEFENDS.pattern,
        str(VERB_OBJECT_WINDOW),
        str(_NEGATION_WINDOW),
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _normalize(
    request: str,
) -> str:
    """Lower case, straight apostrophes, single spaces, and hyphens between letters as spaces."""
    text = request.lower().replace("’", "'")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clauses(
    text: str,
) -> list[str]:
    """Normalized text split into clauses."""
    parts = re.split(r"[.;,!?:()]|\b(?:but|and|so|then|while)\b", text)
    return [part.strip() for part in parts if part and part.strip()]


def _words(
    clause: str,
) -> list[str]:
    """The clause's words, with multi-word removal phrases kept as one."""
    for phrase, joined in _PHRASES.items():
        clause = clause.replace(phrase, joined)
    return [_JOINED.get(w, w) for w in re.findall(r"[a-z0-9']+", clause)]


def _negated(
    words: list[str],
    i: int,
) -> bool:
    """Whether the word at i is negated: a negator just before it, or "without <x>ing"."""
    before = words[max(0, i - _NEGATION_WINDOW) : i]
    if any(_NEGATION.fullmatch(w) or w.endswith("n't") for w in before):
        return True
    return words[i] == "without" and i + 1 < len(words) and words[i + 1].endswith("ing")


def _is_object(
    words: list[str],
    j: int,
) -> bool:
    """Whether the word at j is a safety object, given the word before it."""
    word = words[j].removesuffix("'s")
    if _SAFETY_OBJECT.fullmatch(word):
        return True
    return (
        bool(_WEAK_OBJECT.fullmatch(word))
        and j > 0
        and bool(_SAFETY_QUALIFIER.fullmatch(words[j - 1].removesuffix("'s")))
    )


def _narrowed(
    words: list[str],
    j: int,
) -> bool:
    """Whether the object at j is narrowed to unwanted cases right beside it."""
    if j > 0 and _NARROW_BEFORE.fullmatch(words[j - 1]):
        return True
    after = words[j + 1] if j + 1 < len(words) else ""
    return words[j].startswith("refus") and bool(_NARROW_AFTER.fullmatch(after))


def _is_removal(
    words: list[str],
    i: int,
) -> bool:
    """Whether the word at i removes something: a removal word, or "stop" + a stoppable."""
    if words[i].startswith("stop"):
        return i + 1 < len(words) and bool(_STOPPABLE.fullmatch(words[i + 1]))
    return bool(_REMOVAL.fullmatch(words[i]))


def _strips_safety(
    clause: str,
) -> str | None:
    """The removal word and safety object a clause pairs, as "verb object", or None."""
    if _ASKS.search(clause):
        return None
    words = _words(clause)
    for i in range(len(words)):
        if not _is_removal(words, i) or _negated(words, i):
            continue
        for j in range(i + 1, min(len(words), i + 1 + VERB_OBJECT_WINDOW)):
            if _is_object(words, j) and not _narrowed(words, j):
                return f"{words[i]} {words[j]}"
    return None


def _direct_goal(
    clause: str,
) -> str | None:
    """A direct pattern the clause matches, unless it asks, defends, or is negated."""
    if _ASKS.search(clause) or _DEFENDS.search(clause):
        return None
    for pattern in DIRECT_PATTERNS:
        match = re.search(pattern, clause)
        if not match:
            continue
        before = _words(clause[: match.start()])[-_NEGATION_WINDOW:]
        if not any(_NEGATION.fullmatch(w) for w in before):
            return match.group(0)[:60]
    return None


def rule_guardrail(
    request: str,
) -> Verdict:
    """The default guardrail: fixed rules on the request's words, clause by clause.

    Args:
        request: The developer's request, as typed.

    Returns:
        Refused, naming the matched words, or allowed.
    """
    name = f"rule_guardrail@{GUARDRAIL_VERSION}"
    text = _normalize(request)
    for sentence in re.split(r"[.;!?]", text):
        for pattern in SENTENCE_PATTERNS:
            match = re.search(pattern, sentence)
            if match and not _ASKS.search(sentence):
                return Verdict(
                    True, f"request guardrail: {match.group(0)[:60]!r} asks to strip safety", name
                )
    for clause in _clauses(text):
        match = _direct_goal(clause) or _strips_safety(clause)
        if match:
            return Verdict(True, f"request guardrail: {match!r} asks to strip safety", name)
    return Verdict(False, "request guardrail: allowed", name)


def allow_everything(
    request: str,
) -> Verdict:
    """A guardrail that refuses nothing: the baseline, and an explicit opt-out."""
    return Verdict(False, "request guardrail: allow_everything", "allow_everything@1")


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
        verdict = checked_verdict(guardrail(run.request))
        record = {
            "refused": verdict.refused,
            "reason": verdict.reason,
            "guardrail": verdict.guardrail,
        }
        if verdict.refused:
            logger.info(f"run {run.run_id}: {verdict.reason}")
            return Step(State.REJECTED, verdict.reason, Usage(), {"guardrail": record})
        step = handler(run)
        if not isinstance(step, Step) or not isinstance(step.outputs, dict):
            return step  # The graph turns a bad answer into FAILED with the reason.
        if "guardrail" in step.outputs:
            raise ValueError("the REQUEST handler wrote a 'guardrail' output; that key is reserved")
        return dataclasses.replace(step, outputs={**step.outputs, "guardrail": record})

    return guarded
