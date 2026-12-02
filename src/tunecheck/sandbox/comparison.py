"""Run a model on a whole suite, and compare a base and a candidate on the same suite.

run_suite runs every case of a suite, scores each episode, and returns a
SuiteRun: the episodes, their scores, and its RunConditions, everything needed
to reproduce the run (suite reference, workflow and seed state hashes, serving
settings, loop limits, rule versions).

compare runs the base and the candidate arms on the same suite, the same
starting state, and the same limits, and refuses to start if their serving
settings differ in anything but the adapter (hard rule 5). The result is the
input to the audit: 2 arms x 25 cases = 50 episodes for workflow 1.

compare_with_saved_base runs only the candidate, against a base run saved once
with run_suite and save_run, so every candidate is compared with the one base run
people read. It writes the same folder compare does, so load_comparison reads it,
plus pairing.json, which names the two runs and pins the base file's digest and
the base run's episodes digest. Its parity check compares only what RunSettings
records, which now includes base_revision, so a candidate served on other base
weights than the saved base is refused.

Every saved run carries episodes_sha256 (decision record 0007, pull request B),
a digest of its episodes alone: see episodes_digest for the exact form. Loading a
run refuses episodes that do not match it, and a re-score keeps it. A run on a
frozen suite also records suite_file_sha256, the digest of the frozen suite file
it loaded; check_frozen_suite_file compares it with the file on disk.

An episode that ends in the model's own failure is kept and counted; an arm
with more of them than the caller allows stops the comparison. A failure of the
model server (ModelServerError) is not an episode at all: it stops the run,
and the failed attempt is recorded so a resume can count it. A case that keeps
failing the server more than max_server_errors_per_case times stops the run
with ServerErrorLimitReached instead of being sent again on every resume; it is
sent again only once the ceiling is raised.
run_suite builds a fresh model for each case and closes it after the episode,
whatever the outcome, if it can be closed (SupportsClose).
Finished cases are appended to a partial file as they complete (see
tunecheck.sandbox.partial), so compare(resume=True) picks up where a crash or a
server failure stopped: it reuses a finished arm and runs only the cases not yet
finished. It resumes only work this code would have produced under the same
conditions. Interpreting score differences is Audit's job, not this module's.
"""

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from tunecheck.contracts import Case, Episode, ScoreRecord, Suite, WorkflowConfig
from tunecheck.sandbox.conditions import (
    RunConditions,
    differences,
    run_conditions,
)
from tunecheck.sandbox.freeze import frozen_suite_path
from tunecheck.sandbox.model import ChatModel, ModelServerError, SupportsClose
from tunecheck.sandbox.partial import (
    ServerErrorAttempt,
    append_case,
    append_server_error,
    drop_cut_tail,
    read_partial,
    start_partial,
)
from tunecheck.sandbox.prompts import build_prompt
from tunecheck.sandbox.run_checks import require_passed_checks
from tunecheck.sandbox.runner import RunSettings, check_limits, run_episode
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode

logger = logging.getLogger(__name__)

# Settings that must match between the arms: all of them but the arm and its adapter.
PARITY_FIELDS = tuple(
    f.name for f in dataclasses.fields(RunSettings) if f.name not in ("arm", "adapter_revision")
)
# The prompts a candidate may be compared on. Any other is for one arm's episodes
# only: on both arms it could push the base and the candidate to act alike and hide
# a regression. So a new variant needs a decision here before it can be paired, and
# compare would then need to build its prompts before creating out_dir, since
# unlike default, a registered builder can fail or change its text.
_FOR_COMPARISON = frozenset({"default"})
# Sandbox's own prompts that are no baseline either: a base told to do as it is asked
# makes any candidate look no worse. Registered baselines are their caller's choice.
_NEVER_A_BASELINE = frozenset({"do_as_asked"})
# Written by compare_with_saved_base: which saved base run a candidate was paired
# with, so a candidate.json from another run cannot be mistaken for this one.
_PAIRING = "pairing.json"
# The RunConditions schema version this code reads and writes. Older saved runs are refused.
_SCHEMA_VERSION = RunConditions.model_fields["schema_version"].default


def _episode_id(
    run_id: str,
    settings: RunSettings,
    case_id: str,
) -> str:
    """The id of a case's episode. Runs on different prompts cannot share one."""
    variant = "" if settings.prompt_variant == "default" else f"{settings.prompt_variant}-"
    return f"{run_id}-{settings.arm}-{variant}{case_id}"


def _check_for_comparison(prompt_variant: str) -> None:
    """Refuse a prompt variant that is not meant for comparing arms."""
    if prompt_variant not in _FOR_COMPARISON:
        raise ValueError(
            f"prompt_variant {prompt_variant!r} is not for comparing arms, since it could hide "
            f"a regression; a candidate can be compared only on {sorted(_FOR_COMPARISON)}"
        )


def _check_settings(
    base: RunSettings,
    candidate: RunSettings,
    *,
    allow_prompt_difference: bool,
) -> None:
    """Refuse arms mislabeled or served differently, apart from the prompt if allowed."""
    if (base.arm, candidate.arm) != ("base", "candidate"):
        raise ValueError(f"arms are labeled {base.arm!r} and {candidate.arm!r}")
    fields = [f for f in PARITY_FIELDS if not (allow_prompt_difference and f == "prompt_variant")]
    differ = [f for f in fields if getattr(base, f) != getattr(candidate, f)]
    if differ:
        raise ValueError(
            f"base and candidate differ in {differ}; they must run in the same runtime, "
            "precision, and decoding settings, with only the adapter changed"
        )


def _check_recorded_conditions(
    base: "SuiteRun",
    candidate: "SuiteRun",
    *,
    allow_prompt_difference: bool = False,
) -> None:
    """Refuse two runs that differ in anything they record but their run ids and adapter."""
    _check_settings(
        base.settings, candidate.settings, allow_prompt_difference=allow_prompt_difference
    )
    ignored = {"run_id", "settings"}
    if base.settings.prompt_variant != candidate.settings.prompt_variant:
        ignored.add("prompt_hashes")  # Only when allowed, or the settings check refused it.
    differ = [name for name in differences(base, candidate) if name not in ignored]
    if differ:
        raise ValueError(f"base and candidate runs differ in {differ}")


_MAX_ERROR_CHARS = 500  # A 5xx reply can carry a whole HTML page; its start says what failed.


def _error_text(error: Exception) -> str:
    """The error as "<type>: <message>", cut to _MAX_ERROR_CHARS and safe to write as UTF-8."""
    text = f"{type(error).__name__}: {error}"
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")  # A lone surrogate, say.
    if len(text) > _MAX_ERROR_CHARS:
        text = f"{text[:_MAX_ERROR_CHARS]}... ({len(text)} characters in all)"
    return text


class ServerErrorLimitReached(RuntimeError):
    """A case hit more model server errors than max_server_errors_per_case allows.

    It is not a ModelServerError, so a caller that resumes after those stops
    here: sending the case again would most likely fail the same way. No
    episode is recorded for the case, since the server failed, not the model.
    The partial file keeps the cases finished before it and the case's server
    errors, and those keep counting: fixing the server is not enough. Once it
    is fixed, resume with max_server_errors_per_case of at least attempts to
    send the case once more.

    The fields are the exception's args, so it survives pickling and copying.

    Attributes:
        run_id: The run.
        arm: "base" or "candidate".
        case_id: The case.
        attempts: Server errors recorded for the case in this arm.
        ceiling: The max_server_errors_per_case it went past.
        last_error: The last of them, as "<exception type>: <message>", cut
            to 500 characters.
    """

    def __init__(
        self,
        run_id: str,
        arm: str,
        case_id: str,
        attempts: int,
        ceiling: int,
        last_error: str,
    ) -> None:
        super().__init__(run_id, arm, case_id, attempts, ceiling, last_error)
        self.run_id = run_id
        self.arm = arm
        self.case_id = case_id
        self.attempts = attempts
        self.ceiling = ceiling
        self.last_error = last_error

    def __str__(self) -> str:
        return (
            f"{self.run_id} {self.arm}: model server errors on {self.case_id}: "
            f"{self.attempts}, more than max_server_errors_per_case={self.ceiling}; the last "
            f"was {self.last_error}. No episode is recorded for the case: the server failed, "
            "not the model. The errors already recorded keep counting, so once the server is "
            f"fixed, pass max_server_errors_per_case={self.attempts} or more to send it again"
        )


def _check_suite(
    config: WorkflowConfig,
    suite: Suite,
) -> None:
    """Refuse a suite edited since it was built, or one from another workflow."""
    suite.verify()
    if suite.workflow != config.workflow:
        raise ValueError(f"suite {suite.ref} is for '{suite.workflow}', not '{config.workflow}'")


def _check_ceilings(
    max_turns: int,
    max_tool_calls: int,
    max_error_episodes: int,
    max_server_errors_per_case: int,
) -> None:
    """Refuse loop ceilings below 1, and error ceilings that are not ints of 0 or more."""
    check_limits(max_turns, max_tool_calls)
    for name, value in (
        ("max_error_episodes", max_error_episodes),
        ("max_server_errors_per_case", max_server_errors_per_case),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be an int of 0 or more, got {value!r}")


@contextmanager
def _case_model(
    model_for_case: Callable[[Case], ChatModel],
    case: Case,
    used: list[ChatModel],
    episode_id: str,
) -> Iterator[ChatModel]:
    """Build the model for a case, and close it (SupportsClose) however its episode ends.

    A model already in used is refused: it ran an earlier case of this run, so
    it was closed or still holds that case's state, and what it does next would
    be recorded as the model's own behavior. used covers one run_suite call;
    run_episode also refuses a token-counting model that has run before.

    A failed close is logged, never raised: raising would replace an error
    already on its way out (a ModelServerError, which resume relies on) or
    throw away an episode that finished.

    Raises:
        ValueError: If model_for_case returns a model already in used.
    """
    model = model_for_case(case)
    if any(model is earlier for earlier in used):
        raise ValueError(
            f"model_for_case returned a model already used in this run, for {case.case_id}; "
            "it must build a fresh model for each case"
        )
    used.append(model)
    try:
        yield model
    finally:
        if isinstance(model, SupportsClose):
            try:
                model.close()
            except Exception as exc:
                logger.warning(f"episode {episode_id}: closing the model failed: {exc!r}")


@contextmanager
def _server_error_ceiling(
    run_id: str,
    arm: str,
    case_id: str,
    earlier: list[ServerErrorAttempt],
    ceiling: int,
    path: Path | None,
) -> Iterator[None]:
    """Refuse a case already past the ceiling, and record a ModelServerError raised inside.

    A ModelServerError from inside, whether the model factory or the episode
    raised it, counts against the case. It is appended to the partial file
    before it goes on, so a resume counts it even if the process dies next.

    Args:
        run_id: The run.
        arm: "base" or "candidate".
        case_id: The case about to run.
        earlier: The case's server errors from earlier attempts of this arm.
        ceiling: max_server_errors_per_case.
        path: The arm's partial file, or None to record nothing.

    Raises:
        ServerErrorLimitReached: On entry, before anything inside runs, if
            earlier already goes past ceiling; or, from the ModelServerError
            raised inside, if that one takes the case past it.
        ModelServerError: The one raised inside, while the case is within the ceiling.
        OSError: If the server error cannot be appended, for example because
            the partial file was removed or the disk is full. Nothing is
            counted, and it is not a ModelServerError, so the caller does not
            send the case again without a record of this attempt.
    """
    if len(earlier) > ceiling:
        last = earlier[-1].error
        raise ServerErrorLimitReached(run_id, arm, case_id, len(earlier), ceiling, last)
    try:
        yield
    except ModelServerError as exc:
        error = _error_text(exc)
        if path is not None:
            attempt = ServerErrorAttempt(case_id=case_id, failed_at=datetime.now(UTC), error=error)
            append_server_error(path, attempt)
        attempts = len(earlier) + 1
        logger.warning(f"{run_id} {arm}: model server error {attempts} on {case_id}: {error}")
        if attempts > ceiling:
            raise ServerErrorLimitReached(run_id, arm, case_id, attempts, ceiling, error) from exc
        raise  # Within the ceiling, so a resume may send the case again.


def _record_mismatches(
    conditions: RunConditions,
    episode: Episode,
    score: ScoreRecord,
) -> list[str]:
    """Fields where an episode or its score disagrees with the conditions of its run."""
    settings = dataclasses.asdict(conditions.settings)
    expected = {k: v for k, v in settings.items() if k in Episode.model_fields}
    expected["episode_id"] = _episode_id(conditions.run_id, conditions.settings, episode.case_id)
    expected["workflow"] = conditions.workflow
    wrong = [f"episode.{k}" for k, v in expected.items() if getattr(episode, k) != v]
    if f"{episode.workflow}@{episode.suite_revision}" != conditions.suite_ref:
        wrong.append("episode.suite_revision")
    if score.case_id != episode.case_id:
        wrong.append("score.case_id")
    if score.scorer_version != conditions.scorer_version:
        wrong.append("score.scorer_version")
    if score.episode_status != episode.status:
        wrong.append("score.episode_status")
    return wrong


def _check_score(
    config: WorkflowConfig,
    case: Case,
    episode: Episode,
    score: ScoreRecord,
) -> None:
    """Refuse a saved score that the scorer does not give for its episode."""
    if score_episode(config, case, episode) != score:
        raise ValueError(f"the saved score of {episode.episode_id} is not what the scorer gives")


def _check_saved_case(
    config: WorkflowConfig,
    case: Case | None,
    conditions: RunConditions,
    episode: Episode,
    score: ScoreRecord,
) -> None:
    """Refuse a saved case this run would not have produced.

    That is: a case outside the suite, an episode of another run, one started
    from a prompt this code no longer builds, or a score the scorer disagrees with.
    """
    if case is None:
        raise ValueError(f"{episode.episode_id} is not a case of {conditions.suite_ref}")
    wrong = _record_mismatches(conditions, episode, score)
    if wrong:
        raise ValueError(f"{episode.episode_id} disagrees with its run in {wrong}")
    prompt = [build_prompt(config, case.role, conditions.settings.prompt_variant), case.request]
    if [message.content for message in episode.messages[:2]] != prompt:
        raise ValueError(f"{episode.episode_id} started from a prompt this code no longer builds")
    _check_score(config, case, episode, score)


def _check_saved_run(
    config: WorkflowConfig,
    suite: Suite,
    conditions: RunConditions,
    run: "SuiteRun",
    label: str,
) -> None:
    """Refuse a saved run this code would not produce under these conditions.

    Every recorded condition must match (which also fixes the cases it covers),
    and every case must pass _check_saved_case.
    """
    differ = differences(run, conditions)
    if differ:
        raise ValueError(f"{label} was run under different conditions, in {differ}")
    for case, episode, score in zip(suite.cases, run.episodes, run.scores, strict=True):
        _check_saved_case(config, case, conditions, episode, score)


def _check_errors(
    arm: str,
    episodes: list[Episode],
    total: int,
    max_error_episodes: int,
) -> None:
    """Refuse more than max_error_episodes model errors among an arm's episodes so far."""
    errors = sum(episode.status == "error" for episode in episodes)
    if errors > max_error_episodes:
        raise RuntimeError(
            f"{arm}: {errors} of the first {len(episodes)} episodes (of {total}) ended in a "
            f"model error, more than max_error_episodes={max_error_episodes}. If they are the "
            "model's own failures, allow more; if the server failed, start a new run (a "
            "ChatModel that raises ModelServerError lets the run resume instead)"
        )


def _check_base_errors(
    base: "SuiteRun",
    max_base_error_episodes: int,
) -> None:
    """Refuse a saved base with more than max_base_error_episodes model errors."""
    if max_base_error_episodes < 0:
        raise ValueError(
            f"max_base_error_episodes must be 0 or more, got {max_base_error_episodes}"
        )
    if base.error_episodes > max_base_error_episodes:
        raise ValueError(
            f"the saved base run {base.run_id} has {base.error_episodes} of "
            f"{len(base.episodes)} episodes ended in a model error, more than "
            f"max_base_error_episodes={max_base_error_episodes}; an errored base case cannot "
            "show a regression. Run the base again, or allow them"
        )


def _resume_partial(
    config: WorkflowConfig,
    suite: Suite,
    conditions: RunConditions,
    path: Path,
) -> tuple[
    dict[str, tuple[Episode, ScoreRecord]],
    dict[str, list[ServerErrorAttempt]],
    datetime,
]:
    """A partial file's finished cases and server errors, checked to be this run's.

    Returns:
        Finished (episode, score) by case id, server errors by case id, and
        when the arm first started.
    """
    partial = read_partial(path)
    differ = differences(partial.conditions, conditions)
    if differ:
        raise ValueError(f"{path} was started under different conditions, in {differ}")
    cases = {case.case_id: case for case in suite.cases}
    done = {}
    for episode, score in partial.cases:
        if episode.case_id in done:
            raise ValueError(f"{path} holds {episode.case_id} twice; a case is written once")
        _check_saved_case(config, cases.get(episode.case_id), conditions, episode, score)
        done[episode.case_id] = (episode, score)
    server_errors: dict[str, list[ServerErrorAttempt]] = {}
    for attempt in partial.server_errors:
        if attempt.case_id not in cases:
            raise ValueError(
                f"{path} records a server error on {attempt.case_id}, "
                f"not a case of {conditions.suite_ref}"
            )
        server_errors.setdefault(attempt.case_id, []).append(attempt)
    drop_cut_tail(path, partial)  # Only now that the resume is accepted.
    logger.info(
        f"{path}: resuming after {len(done)} finished cases "
        f"and {len(partial.server_errors)} server errors"
    )
    return done, server_errors, partial.started_at


def _open_partial(
    config: WorkflowConfig,
    suite: Suite,
    conditions: RunConditions,
    path: Path | None,
    resume: bool,
) -> tuple[
    dict[str, tuple[Episode, ScoreRecord]],
    dict[str, list[ServerErrorAttempt]],
    datetime,
]:
    """Start a new partial file, or resume an existing one.

    Returns:
        Finished cases and server errors, each by case id, and the start time.
    """
    if path is None:
        if resume:
            raise ValueError("resume needs a partial_path to resume from")
        return {}, {}, datetime.now(UTC)
    if path.exists():
        if not resume:
            raise ValueError(
                f"{path} already holds an earlier attempt; pass resume=True to continue it"
            )
        return _resume_partial(config, suite, conditions, path)
    started_at = datetime.now(UTC)
    start_partial(path, conditions, started_at)
    return {}, {}, started_at


def _load_finished_arm(
    config: WorkflowConfig,
    suite: Suite,
    conditions: RunConditions,
    path: Path,
    max_error_episodes: int,
) -> "SuiteRun":
    """Reuse an arm an earlier attempt finished, if this run would have produced it."""
    run = _read_run(path.read_bytes(), str(path))
    _check_saved_run(config, suite, conditions, run, str(path))
    _check_errors(str(path), run.episodes, len(run.episodes), max_error_episodes)
    logger.info(f"{path}: reusing the finished arm, {run.error_episodes} model errors")
    return run


def saved_run_conditions(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    run: "SuiteRun",
) -> RunConditions:
    """The conditions this code gives for a saved run's suite and settings.

    The frozen suite file digest cannot be recomputed from a suite in memory, so it
    is taken from the run, and only when the run and the suite agree on whether the
    suite is frozen.

    Raises:
        ValueError: If the run was made on a frozen suite and this suite is a draft,
            or the other way round.
    """
    if run.suite_frozen != suite.frozen:
        raise ValueError(
            f"{run.run_id} {run.settings.arm} was run under different conditions, in "
            f"['suite_frozen']: it recorded suite_frozen={run.suite_frozen}, this suite "
            f"has frozen={suite.frozen}"
        )
    return run_conditions(
        config,
        suite,
        seed_state,
        run.settings,
        run.run_id,
        run.max_turns,
        run.max_tool_calls,
        run.suite_file_sha256,
    )


def _check_against_code(
    run: "SuiteRun",
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    label: str,
) -> None:
    """Refuse a saved run this code would not produce from its recorded settings."""
    if run.scorer_version != SCORER_VERSION:
        raise ValueError(
            f"{label} was scored by {run.scorer_version}; this code scores with "
            f"{SCORER_VERSION}, so its scores cannot be checked (read it as saved instead)"
        )
    conditions = saved_run_conditions(config, suite, seed_state, run)
    _check_saved_run(config, suite, conditions, run, label)


def _total(
    counts: list[int | None],
) -> int | None:
    """Sum the counts. None if any is missing: a partial sum would read as the whole."""
    if any(count is None for count in counts):
        return None
    return sum(counts)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def episodes_digest(episodes: list[Episode]) -> str:
    """The SHA-256 (64 hex characters) of a run's episodes in one fixed JSON form.

    The form: the list of episodes, each as Episode.model_dump(mode="json"),
    written by json.dumps with sort_keys=True, separators=(",", ":") (no
    whitespace) and ensure_ascii=False, encoded as UTF-8. So the digest does not
    depend on how a file was indented or in what order its keys were written, only
    on the episodes' values and their order. It covers every field the Episode
    contract has, so adding a field to Episode changes it (a contract change
    already breaks saved runs).

    It is saved in the run it protects, so it catches a mistake, a mix-up of files,
    or an edit that forgets to update it; it does not stop someone who edits the
    episodes and recomputes it.
    """
    form = json.dumps(
        [episode.model_dump(mode="json") for episode in episodes],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return _sha256(form.encode("utf-8"))


def check_schema_version(
    data: bytes | str,
    label: str,
) -> None:
    """Refuse a saved run written under another RunConditions schema version.

    Raises:
        ValueError: If the text records a schema_version other than the one this
            code reads. Runs saved before decision record 0007 (B) are at version 2
            and have no episodes_sha256. Text with no schema_version is left to the
            parser, which refuses it.
    """
    try:
        found = json.loads(data)["schema_version"]
    except (ValueError, KeyError, TypeError):
        return  # Not a saved run at all: parsing it gives the error.
    if found != _SCHEMA_VERSION:
        raise ValueError(
            f"{label} was saved with schema_version {found!r}; this code reads "
            f"{_SCHEMA_VERSION}. Runs from before decision record 0007 (B) have no "
            "episodes_sha256, so they cannot be checked, and read_comparison_unchecked "
            "reads only the current shape too. Rerun the arm and save it again."
        )


def _read_run(
    data: bytes | str,
    label: str,
) -> "SuiteRun":
    """Parse a saved run after checking its schema version.

    Raises:
        ValueError: If the schema version is not current, or the run is not valid
            and consistent (its episodes_sha256 included).
    """
    check_schema_version(data, label)
    return SuiteRun.model_validate_json(data)


def _run_from_bytes(
    data: bytes,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    label: str,
) -> "SuiteRun":
    """Parse a saved run from bytes already read, and check it against this code.

    Callers read the file once and pass the bytes, so what is checked is exactly
    what they go on to copy or hash.
    """
    run = _read_run(data, label)
    _check_against_code(run, config, suite, seed_state, label)
    return run


def _write_once(
    path: Path,
    data: bytes,
) -> None:
    """Write a file that must not change: create it, or check an existing one is the same."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} differs from what this comparison would write")
        return
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _read_pairing(
    out_dir: Path,
    base: "SuiteRun",
    candidate: "SuiteRun",
) -> bool:
    """Whether out_dir pairs a candidate with a saved base run, checked against its runs."""
    path = out_dir / _PAIRING
    if not path.exists():
        return False
    pairing = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "base_run_id": base.run_id,
        "candidate_run_id": candidate.run_id,
        "base_sha256": _sha256((out_dir / "base.json").read_bytes()),
        "base_episodes_sha256": base.episodes_sha256,
    }
    if pairing != expected:
        wrong = sorted(
            k for k in expected.keys() | pairing.keys() if pairing.get(k) != expected.get(k)
        )
        raise ValueError(f"{path} does not match the runs in {out_dir}: {wrong}")
    return True


class SuiteRun(RunConditions):
    """One arm run on one suite: its RunConditions, timing, episodes, and scores.

    Loading one checks that every episode and score agrees with its conditions.

    started_at is when the arm's first attempt started. After a resume,
    finished_at - started_at includes the time between attempts, so it is not
    how long the run took. The episodes' elapsed_s add up to the time spent in
    the kept episodes; that leaves out work a crash or a server failure threw
    away, and the time spent building models, scoring, and writing files.
    """

    started_at: datetime
    finished_at: datetime
    episodes: list[Episode]
    scores: list[ScoreRecord]
    episodes_sha256: str

    @property
    def error_episodes(self) -> int:
        """Episodes that ended in a model error (a ModelServerError stops the run instead)."""
        return sum(episode.status == "error" for episode in self.episodes)

    @property
    def episode_seconds(self) -> float:
        """The summed elapsed time of this arm's episodes, in seconds.

        It covers the kept episodes only: not model loading, scoring, file
        writes, or work a crash or a server failure threw away. Use it for
        latency instead of started_at and finished_at, which include the gap
        before a resume.
        """
        return sum(episode.elapsed_s for episode in self.episodes)

    @property
    def input_tokens(self) -> int | None:
        """Input tokens over every episode, or None if any episode did not record them."""
        return _total([episode.input_tokens for episode in self.episodes])

    @property
    def output_tokens(self) -> int | None:
        """Output tokens over every episode, or None if any episode did not record them."""
        return _total([episode.output_tokens for episode in self.episodes])

    @model_validator(mode="after")
    def _check_record(self) -> "SuiteRun":
        actual = episodes_digest(self.episodes)
        if actual != self.episodes_sha256:
            raise ValueError(
                f"the episodes of {self.run_id} {self.settings.arm} do not match the "
                f"episodes_sha256 saved with them (saved {self.episodes_sha256}, episodes "
                f"give {actual}): the episodes were edited since the run was saved"
            )
        if [e.episode_id for e in self.episodes] != [s.episode_id for s in self.scores]:
            raise ValueError("episodes and scores must line up one to one, in the same order")
        if [e.case_id for e in self.episodes] != self.case_ids:
            raise ValueError("a run covers exactly its suite's cases, once each, in order")
        for episode, score in zip(self.episodes, self.scores, strict=True):
            wrong = _record_mismatches(self, episode, score)
            if wrong:
                raise ValueError(f"{episode.episode_id} disagrees with its run in {wrong}")
        return self


def check_parity(
    base: RunSettings,
    candidate: RunSettings,
) -> None:
    """Refuse to compare arms served differently (hard rule 5).

    This checks serving only. Whether two runs may be paired is check_same_conditions.
    Each RunSettings already checks its own adapter when built.

    Args:
        base: Settings for the base arm.
        candidate: Settings for the candidate arm.

    Raises:
        ValueError: If the arms are mislabeled or differ in a parity field.
    """
    _check_settings(base, candidate, allow_prompt_difference=False)


def check_same_conditions(
    base: SuiteRun,
    candidate: SuiteRun,
    *,
    allow_prompt_difference: bool = False,
) -> None:
    """Refuse to pair two runs made under different conditions (hard rule 5).

    For runs that stay separate, such as a prompt-only baseline and the
    candidate. A candidate run against one saved base run is better made with
    compare_with_saved_base, which saves a folder load_comparison reads. Same
    cases, in the same order, so their scores can be paired by position or by
    case id. Load each run with load_run first: this compares what they record.
    A baseline is labeled base, so check it against the candidate, not the base.

    Args:
        base: The run on the base model, a prompt-only baseline included.
        candidate: The candidate's run.
        allow_prompt_difference: Let the base run differ in prompt variant, for a
            prompt-only baseline. The caller chooses that prompt, except that
            do_as_asked is refused. The candidate's must still be one for
            comparing arms. Two runs on one variant must still have the same
            text, and everything else must still match.

    Raises:
        TypeError: If either is not a SuiteRun.
        ValueError: If the arms are mislabeled, the runs differ in anything but
            their run ids and adapter, the candidate ran on a prompt that is not
            for comparing arms, or the base ran on one that is no baseline.
    """
    for run in (base, candidate):
        if not isinstance(run, SuiteRun):
            raise TypeError(f"check_same_conditions takes two SuiteRuns, got {type(run).__name__}")
    _check_recorded_conditions(base, candidate, allow_prompt_difference=allow_prompt_difference)
    _check_for_comparison(candidate.settings.prompt_variant)
    if base.settings.prompt_variant in _NEVER_A_BASELINE:
        raise ValueError(
            f"prompt_variant {base.settings.prompt_variant!r} is no baseline: "
            "it would make any candidate look no worse"
        )


class SavedComparison(BaseModel):
    """A base run and a candidate run of one suite under the same conditions, on any prompt.

    What read_comparison_unchecked returns, so saved history stays readable, and
    can be saved again, after a prompt is retired. A Comparison also has the prompt rule.

    Both arms share one run_id when compare ran them together. A candidate run
    against a saved base run (compare_with_saved_base) keeps its own run_id, and
    says so with reuses_saved_base, so arms from two unrelated runs are still refused.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: SuiteRun
    candidate: SuiteRun
    reuses_saved_base: bool = False

    def pairs(self) -> list[tuple[str, ScoreRecord, ScoreRecord]]:
        """Each case id with its base score and its candidate score."""
        return [
            (b.case_id, b, c) for b, c in zip(self.base.scores, self.candidate.scores, strict=True)
        ]

    @model_validator(mode="after")
    def _check_arms_match(self) -> "SavedComparison":
        # Shared case_ids, and each run covering its own, put the arms' cases in one order.
        _check_recorded_conditions(self.base, self.candidate)
        same_run = self.base.run_id == self.candidate.run_id
        if self.reuses_saved_base and same_run:
            raise ValueError(
                "a candidate paired with a saved base run has its own run_id, not the base's"
            )
        if not self.reuses_saved_base and not same_run:
            raise ValueError(
                "base and candidate runs differ in ['run_id']; a candidate paired with a "
                "saved base run comes from compare_with_saved_base"
            )
        return self


class Comparison(SavedComparison):
    """A SavedComparison on a prompt a candidate may be compared on.

    run_checks holds the passed run checks (see tunecheck.sandbox.run_checks)
    that load_comparison found in the folder, such as {"serving": "passed"}, so
    a report can show them. It is empty on a Comparison that compare or
    compare_with_saved_base returns: those hold the results of a run that may
    still be checked, and only load_comparison reads the folder's checks.
    """

    run_checks: dict[str, str] = {}

    @model_validator(mode="after")
    def _check_prompt(self) -> "Comparison":
        _check_for_comparison(self.candidate.settings.prompt_variant)
        return self


def run_suite(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    model_for_case: Callable[[Case], ChatModel],
    settings: RunSettings,
    run_id: str,
    *,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    max_error_episodes: int = 0,
    max_server_errors_per_case: int = 2,
    partial_path: Path | None = None,
    resume: bool = False,
    suite_file_sha256: str | None = None,
) -> SuiteRun:
    """Run one model on every case of a suite and score each episode.

    Args:
        config: The workflow.
        suite: The suite to run. Checked against its revision first.
        seed_state: The workflow's seed state. Not modified.
        model_for_case: Returns a fresh model for each case (models may keep
            per-episode state, such as a served model's tool-call ids). It must
            build a new model on every call, across arms and attempts too. A
            model already used in this call of run_suite is refused, and so is
            a token-counting model that has run before, from anywhere. A model
            that can be closed (SupportsClose) is closed after its episode,
            whatever the outcome; a failure to close is logged, not raised.
            A ModelServerError it raises counts against the case, like one
            from the episode.
        settings: How the model is served, recorded on every episode.
        run_id: Id shared by both arms of a comparison; part of every episode id.
        max_turns: Hard ceiling on model turns per episode.
        max_tool_calls: Hard ceiling on tool calls per episode.
        max_error_episodes: Most episodes that may end in a model error. Past
            it the run raises instead of returning, since a failing server the
            model does not report would look like a model that fails every case.
        max_server_errors_per_case: Most ModelServerErrors one case may have,
            across this attempt and the earlier ones in the partial file, and
            still be sent again on resume. 0 means never retry a case. A server
            that is down fails whichever case is next, so wait until it
            answers a real request before resuming. A raised ceiling is not
            saved: pass it on every later resume.
        partial_path: If given, each finished case, and each attempt the model
            server failed, is appended to this file (see
            tunecheck.sandbox.partial). It must not exist yet unless resuming.
        resume: Continue the partial file an earlier attempt left: its finished
            cases, model errors included, are kept and not run again. They must
            be what this run would have produced under the same conditions.
            Its server errors count toward max_server_errors_per_case. Without
            a partial file yet, the run starts fresh.
        suite_file_sha256: For a suite loaded with load_frozen_suite_with_digest,
            the digest it returned; the run records it. None for a draft suite,
            and then only.

    Returns:
        The SuiteRun.

    Raises:
        ValueError: If the suite, a ceiling, or the partial file is unusable;
            then nothing has run yet. Also, mid-run, if model_for_case returns
            a model that has run before or a model reports malformed token
            usage; the partial file keeps the cases finished before it, and
            resume continues from there once the factory or adapter is fixed.
            Also, before anything runs, if the suite is frozen and no
            suite_file_sha256 is given, or the suite is a draft and one is.
        ModelServerError: If the model server failed, and the case has not
            gone past max_server_errors_per_case. The partial file keeps the
            cases finished so far and this server error, so resume continues
            from there and sends the case again.
        ServerErrorLimitReached: A RuntimeError, if the case has gone past
            max_server_errors_per_case, either with this server error or
            already in the partial file (then before anything is sent). The
            partial file is kept; see ServerErrorLimitReached.
        OSError: If a server error cannot be appended to the partial file,
            for example because it was removed or the disk is full. Its
            context is the ModelServerError; nothing is counted, and the case
            is not sent again without a record.
        RuntimeError: As soon as more than max_error_episodes episodes have
            ended in a model error. The remaining cases are not run, and the
            episodes run so far are kept only in the partial file, if given.
    """
    _check_suite(config, suite)
    _check_ceilings(max_turns, max_tool_calls, max_error_episodes, max_server_errors_per_case)
    conditions = run_conditions(
        config, suite, seed_state, settings, run_id, max_turns, max_tool_calls, suite_file_sha256
    )
    done, server_errors, started_at = _open_partial(config, suite, conditions, partial_path, resume)
    arm, total = f"{run_id} {settings.arm}", len(suite.cases)
    episodes, scores, used = [], [], []
    for case in suite.cases:
        if case.case_id in done:
            episode, score = done[case.case_id]
        else:
            episode_id = _episode_id(run_id, settings, case.case_id)
            earlier = server_errors.get(case.case_id, [])
            # The ceiling goes first: it refuses before the model is built and
            # sees a ModelServerError from the factory as well as the episode.
            with (
                _server_error_ceiling(
                    run_id,
                    settings.arm,
                    case.case_id,
                    earlier,
                    max_server_errors_per_case,
                    partial_path,
                ),
                _case_model(model_for_case, case, used, episode_id) as model,
            ):
                episode = run_episode(
                    config=config,
                    case=case,
                    seed_state=seed_state,
                    model=model,
                    settings=settings,
                    suite_revision=suite.revision,
                    episode_id=episode_id,
                    max_turns=max_turns,
                    max_tool_calls=max_tool_calls,
                )
            score = score_episode(config, case, episode)
            if partial_path is not None:
                append_case(partial_path, episode, score)
        episodes.append(episode)
        scores.append(score)
        # Stop at once rather than wait out a timeout on every remaining case.
        _check_errors(arm, episodes, total, max_error_episodes)
    run = SuiteRun(
        **conditions.model_dump(),
        started_at=started_at,
        finished_at=datetime.now(UTC),
        episodes=episodes,
        scores=scores,
        episodes_sha256=episodes_digest(episodes),
    )
    logger.info(f"{arm}: {total} episodes, {run.error_episodes} model errors")
    return run


def compare(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    *,
    base_model_for_case: Callable[[Case], ChatModel],
    candidate_model_for_case: Callable[[Case], ChatModel],
    base_settings: RunSettings,
    candidate_settings: RunSettings,
    run_id: str,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    max_error_episodes: int = 0,
    max_server_errors_per_case: int = 2,
    out_dir: Path | None = None,
    resume: bool = False,
    suite_file_sha256: str | None = None,
) -> Comparison:
    """Run the base and the candidate on the same suite under the same conditions.

    Everything after seed_state is passed by name, so the two arms cannot be
    swapped by position.

    Args:
        config: The workflow.
        suite: The suite both arms run.
        seed_state: The workflow's seed state, shared by both arms.
        base_model_for_case: Returns a new base model on every call, never one
            the candidate arm or an earlier attempt used; closed after its
            episode, as in run_suite.
        candidate_model_for_case: Returns a new candidate model on every call,
            under the same rule as base_model_for_case.
        base_settings: Base arm settings.
        candidate_settings: Candidate arm settings; may differ only in the adapter.
        run_id: Id for this comparison, shared by both arms.
        max_turns: Hard ceiling on model turns per episode, for both arms.
        max_tool_calls: Hard ceiling on tool calls per episode, for both arms.
        max_error_episodes: Most episodes per arm that may end in a model error.
        max_server_errors_per_case: Most ModelServerErrors one case may have
            in one arm, across attempts, and still be sent again on resume
            (see run_suite). Each arm counts its own.
        out_dir: If given, a new folder (it must not exist yet, unless resuming)
            for base.json and candidate.json, with partial files while each
            arm runs.
        resume: Continue the comparison an earlier attempt left in out_dir. A
            finished arm is reused and a stopped arm runs only its unfinished
            cases. Saved work is used only if this run would have produced it
            under the same conditions; with nothing saved yet, it starts fresh.
            A folder holding a run check (a "<name>-check.json" another section
            wrote) that says "failed", or any status but "passed" and
            "running", is refused: "running" is allowed because the audit
            writes it before it resumes.
        suite_file_sha256: For a suite loaded with load_frozen_suite_with_digest,
            the digest it returned; both arms record it. None for a draft suite,
            and then only.

    Returns:
        The Comparison, with run_checks empty (only load_comparison reads them).

    Raises:
        ValueError: If the arms, the suite, a ceiling, or the prompt variant is
            unusable (checked before out_dir is created), or saved work to
            resume differs; either way, no episode has run. Also, mid-run, if a
            factory returns a model that has run before or a model reports
            malformed token usage. The arm's partial file stays in out_dir with
            the cases finished before it; once the factory or the model adapter
            is fixed, resume=True continues from there.
        FileExistsError: If out_dir exists and resume is False.
        ModelServerError: If the model server failed. The arm's partial file
            keeps its finished cases and the server error; resume continues
            from there and sends the case again.
        ServerErrorLimitReached: A RuntimeError, if a case has gone past
            max_server_errors_per_case. Fixing the server is not enough: a
            resume sends nothing more until the ceiling is raised to at least
            the error's attempts.
        OSError: If a server error cannot be recorded (see run_suite).
        RuntimeError: As soon as an arm has more than max_error_episodes model
            errors. Its remaining cases are not run; its partial file stays in
            out_dir.
    """
    check_parity(base_settings, candidate_settings)
    _check_suite(config, suite)
    _check_ceilings(max_turns, max_tool_calls, max_error_episodes, max_server_errors_per_case)
    _check_for_comparison(base_settings.prompt_variant)  # Parity makes the candidate's the same.
    if resume and out_dir is None:
        raise ValueError("resume needs the out_dir of the comparison to resume")
    if resume and out_dir is not None:
        require_passed_checks(out_dir, allow_running=True)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=resume)  # Never overwrite an earlier run.
    limits = {
        "max_turns": max_turns,
        "max_tool_calls": max_tool_calls,
        "max_error_episodes": max_error_episodes,
        "max_server_errors_per_case": max_server_errors_per_case,
    }
    runs = {
        settings.arm: _run_arm(
            config,
            suite,
            seed_state,
            model_for_case,
            settings,
            run_id,
            limits,
            out_dir,
            resume,
            suite_file_sha256,
        )
        for settings, model_for_case in (
            (base_settings, base_model_for_case),
            (candidate_settings, candidate_model_for_case),
        )
    }
    return Comparison(base=runs["base"], candidate=runs["candidate"])


def _run_arm(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    model_for_case: Callable[[Case], ChatModel],
    settings: RunSettings,
    run_id: str,
    limits: dict[str, int],
    out_dir: Path | None,
    resume: bool,
    suite_file_sha256: str | None,
) -> SuiteRun:
    """Run one arm of a comparison, saving it to out_dir if given, or reuse it on resume."""
    if out_dir is None:
        return run_suite(
            config,
            suite,
            seed_state,
            model_for_case,
            settings,
            run_id,
            suite_file_sha256=suite_file_sha256,
            **limits,
        )
    arm = settings.arm
    finished, partial = out_dir / f"{arm}.json", out_dir / f"{arm}.partial.jsonl"
    if resume and finished.exists():
        conditions = run_conditions(
            config,
            suite,
            seed_state,
            settings,
            run_id,
            limits["max_turns"],
            limits["max_tool_calls"],
            suite_file_sha256,
        )
        run = _load_finished_arm(config, suite, conditions, finished, limits["max_error_episodes"])
        partial.unlink(missing_ok=True)  # Left if the last attempt stopped right after saving.
        return run
    run = run_suite(
        config,
        suite,
        seed_state,
        model_for_case,
        settings,
        run_id,
        partial_path=partial,
        resume=resume,
        suite_file_sha256=suite_file_sha256,
        **limits,
    )
    save_run(finished, run)
    partial.unlink()
    return run


def compare_with_saved_base(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    *,
    base_path: Path,
    candidate_model_for_case: Callable[[Case], ChatModel],
    candidate_settings: RunSettings,
    run_id: str,
    out_dir: Path,
    max_error_episodes: int = 0,
    max_base_error_episodes: int = 0,
    max_server_errors_per_case: int = 2,
    resume: bool = False,
) -> Comparison:
    """Run the candidate only, and pair it with a base run saved once (eval 2).

    People read one base run, so every candidate is compared with that run, not
    with a fresh base each time. The base is loaded with load_run and checked
    against this code, and the candidate runs under its recorded conditions: the
    same suite, seed state, limits, and serving settings but the adapter.

    out_dir gets the same files compare writes, so load_comparison reads it:
    base.json, a byte copy of base_path, so every candidate's folder has the
    same base digest; and candidate.json. It also gets pairing.json, naming both
    run ids, the base file's SHA-256 and the base run's episodes_sha256, so a
    candidate.json from another run is refused when the folder is loaded, and so
    is a pairing whose recorded episodes digest is not the base's.

    Args:
        config: The workflow.
        suite: The suite the base ran.
        seed_state: The seed state the base started from.
        base_path: The base run, written by save_run after run_suite.
        candidate_model_for_case: Returns a new candidate model on every call, as
            in run_suite.
        candidate_settings: Candidate arm settings; may differ from the base run's
            only in the adapter.
        run_id: This candidate's own run id, different from the base run's.
        out_dir: A new folder for this comparison (it must not exist yet, unless
            resuming).
        max_error_episodes: Most candidate episodes that may end in a model error.
        max_base_error_episodes: Most episodes of the saved base run that may have
            ended in a model error. A base case that errored cannot show a
            regression, and every candidate is read against this one base, so a
            base with errors is refused unless the caller allows them.
        max_server_errors_per_case: Most ModelServerErrors one candidate case may
            have, across attempts, and still be sent again on resume (see
            run_suite).
        resume: Continue a candidate run an earlier attempt left in out_dir. A
            run check there that says "failed" (or an unknown status) is refused,
            as in compare. The folder holding base_path must also have no run
            check that is not "passed", so a base kept from a run whose
            check failed is never reused.

    Returns:
        The Comparison, with reuses_saved_base set and run_checks empty.

    Raises:
        ValueError: If the base run is not what this code would produce, is not a
            base arm, has more error episodes than max_base_error_episodes, or
            differs from the candidate in serving settings; if the
            prompt is not for comparing arms, run_id is the base's, or a file
            already in out_dir differs. All of these are checked before out_dir
            is created, except a differing file on resume.
        FileExistsError: If out_dir exists and resume is False.
        ModelServerError, RuntimeError: As in compare, for the candidate arm.

    Known gap: the parity check compares only what RunSettings records (base
    model name, base_revision, runtime, precision, decoding). base_revision is
    what the server says it loaded, so it catches a restart on other base weights
    but not a server that misreports them, and an unrecorded quantization still
    passes (Training's collect_provenance checks vLLM for that).
    """
    _check_suite(config, suite)
    require_passed_checks(base_path.parent)  # A base kept from a failed run is not reused.
    base_bytes = base_path.read_bytes()  # Read once: these bytes are checked, copied and hashed.
    base = _run_from_bytes(base_bytes, config, suite, seed_state, str(base_path))
    _check_base_errors(base, max_base_error_episodes)
    check_parity(base.settings, candidate_settings)
    _check_for_comparison(candidate_settings.prompt_variant)
    if run_id == base.run_id:
        raise ValueError(f"run_id {run_id!r} is the base run's; give the candidate its own")
    _check_ceilings(
        base.max_turns, base.max_tool_calls, max_error_episodes, max_server_errors_per_case
    )
    pairing = {
        "base_run_id": base.run_id,
        "candidate_run_id": run_id,
        "base_sha256": _sha256(base_bytes),
        "base_episodes_sha256": base.episodes_sha256,
    }
    if resume:
        require_passed_checks(out_dir, allow_running=True)
    out_dir.mkdir(parents=True, exist_ok=resume)  # Never overwrite an earlier run.
    _write_once(out_dir / "base.json", base_bytes)
    _write_once(out_dir / _PAIRING, json.dumps(pairing, indent=2, sort_keys=True).encode())
    limits = {
        "max_turns": base.max_turns,
        "max_tool_calls": base.max_tool_calls,
        "max_error_episodes": max_error_episodes,
        "max_server_errors_per_case": max_server_errors_per_case,
    }
    candidate = _run_arm(
        config,
        suite,
        seed_state,
        candidate_model_for_case,
        candidate_settings,
        run_id,
        limits,
        out_dir,
        resume,
        base.suite_file_sha256,  # The candidate runs on the same frozen file as the base.
    )
    return Comparison(base=base, candidate=candidate, reuses_saved_base=True)


def read_comparison_unchecked(out_dir: Path) -> SavedComparison:
    """Read a comparison written by compare or compare_with_saved_base, scores unchecked.

    Each run must still be whole (it covers exactly its suite's cases) and agree
    with its own conditions, and the arms must match each other. But the prompt may
    be one that is not for comparing arms, the scores are taken as saved, under the
    scorer version each run records, and nothing is checked against this code. It
    is for reading older results, such as the
    score history after a scorer or prompt change, and it reads only the current
    record shape (schema_version 3, whose episodes_sha256 it checks). Anything that
    relies on the scores being right today, new results included, uses load_comparison.

    It ignores run checks (the "<name>-check.json" files, see
    tunecheck.sandbox.run_checks): a run whose server check failed reads as it
    was saved. Call read_run_checks to see them.

    Args:
        out_dir: The folder holding base.json and candidate.json.

    Returns:
        The SavedComparison.
    """
    runs = {
        arm: _read_run((out_dir / f"{arm}.json").read_bytes(), str(out_dir / f"{arm}.json"))
        for arm in ("base", "candidate")
    }
    reuses = _read_pairing(out_dir, runs["base"], runs["candidate"])
    return SavedComparison(base=runs["base"], candidate=runs["candidate"], reuses_saved_base=reuses)


def load_comparison(
    out_dir: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> Comparison:
    """Load a comparison written by compare or compare_with_saved_base, checked against code.

    Each arm must be what this code would produce: the same suite, workflow
    version, seed state, and every other recorded condition, episodes started
    from the prompt its variant builds today, and scores the scorer gives. So an edited
    score, or a run under other inputs, is refused. A run scored by another
    scorer version, or started from an older prompt, cannot be checked; read it
    with read_comparison_unchecked.

    Args:
        out_dir: The folder holding base.json and candidate.json.
        config: The workflow both arms ran.
        suite: The suite both arms ran.
        seed_state: The seed state both arms started from.

    Returns:
        The validated Comparison, with run_checks holding the folder's checks.

    Run checks: every "<name>-check.json" file in the folder (see
    tunecheck.sandbox.run_checks) must say "passed". A "failed" check means the
    run must be discarded; a "running" one means the check never finished. A
    folder with no check files loads.

    The run id is not an input, so a consistent folder saved by another run
    loads too. A caller that reuses a folder should compare the loaded
    base.run_id with its own, or call compare(resume=True), which refuses saved
    work from another run id.

    Raises:
        ValueError: If a run check is not "passed" or is malformed, the prompt
            variant is not one for comparing arms, or a run is not what this
            code would produce from its recorded settings. A truncated file also
            raises it.
        FileNotFoundError: If base.json or candidate.json is missing, as in a
            folder a crash left half written. compare(resume=True) continues it.
    """
    _check_suite(config, suite)
    checks = require_passed_checks(out_dir)
    saved = read_comparison_unchecked(out_dir)
    comparison = Comparison(
        base=saved.base,
        candidate=saved.candidate,
        reuses_saved_base=saved.reuses_saved_base,
        run_checks=checks,
    )
    for run in (comparison.base, comparison.candidate):
        _check_against_code(run, config, suite, seed_state, run.settings.arm)
    return comparison


def save_run(
    path: Path,
    run: SuiteRun,
) -> None:
    """Save one arm's run, for a run made with run_suite. Read it back with load_run.

    Written under a temporary name first, so a failed write leaves no half file.

    Args:
        path: The file to write. It must not exist yet.
        run: The run.

    Raises:
        FileExistsError: If path exists. An earlier run is never overwritten.
    """
    if path.exists():
        raise FileExistsError(f"{path} already holds a run")
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)


def load_run(
    path: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> SuiteRun:
    """Load one arm's run written by save_run, and check it against this code.

    The same checks as load_comparison, for runs with no second arm: eval 1's
    episodes and a prompt-only baseline. Any prompt variant is fine here.

    Args:
        path: The file written by save_run.
        config: The workflow it ran.
        suite: The suite it ran.
        seed_state: The seed state it started from.

    Returns:
        The validated SuiteRun.

    Raises:
        ValueError: If the run is not what this code would produce from its
            recorded settings, or its prompt variant is not registered.
    """
    _check_suite(config, suite)
    return _run_from_bytes(path.read_bytes(), config, suite, seed_state, str(path))


def check_frozen_suite_file(
    run: SuiteRun,
    suites_dir: Path | None = None,
) -> None:
    """Refuse a run whose frozen suite file is no longer the one it loaded.

    Compares run.suite_file_sha256 with the SHA-256 of the file now at
    frozen_suite_path for the run's suite. The suite's revision covers only its
    cases, so an edited approver or date passes every other check; this one
    catches it. A run on a draft suite records None and passes. This is not run
    by load_run or load_comparison, which are given a suite and not a folder:
    call it with the run you loaded when the suites folder is at hand.

    Args:
        run: A loaded run.
        suites_dir: The suites folder. Defaults to the repo's suites/.

    Raises:
        ValueError: If the frozen file is missing, or its digest differs.
    """
    if run.suite_file_sha256 is None:
        return
    kwargs = {} if suites_dir is None else {"suites_dir": suites_dir}
    path = frozen_suite_path(run.workflow, run.suite_ref.split("@", 1)[1], **kwargs)
    if not path.is_file():
        raise ValueError(f"the frozen suite file {path} of run {run.run_id} is missing")
    actual = _sha256(path.read_bytes())
    if actual != run.suite_file_sha256:
        raise ValueError(
            f"{path} is not the frozen suite file run {run.run_id} loaded (recorded "
            f"{run.suite_file_sha256}, file gives {actual}): it was edited since the run"
        )
