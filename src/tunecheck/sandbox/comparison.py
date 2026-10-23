"""Run a model on a whole suite, and compare a base and a candidate on the same suite.

run_suite runs every case of a suite, scores each episode, and returns a
SuiteRun: the episodes, their scores, and everything needed to reproduce the
run (suite reference, workflow and seed state hashes, serving settings, loop
limits, rule versions).

compare runs the base and the candidate arms on the same suite, the same
starting state, and the same limits, and refuses to start if their serving
settings differ in anything but the adapter (hard rule 5). The result is the
input to the audit: 2 arms x 25 cases = 50 episodes for workflow 1.

An arm with more model errors than the caller allows (a server that died, for
example) stops the comparison instead of producing one that looks like a
regression. Finished cases are appended to a partial file as they complete, so
a crash part way through keeps every episode already run. Interpreting score
differences is Audit's job, not this module's.
"""

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from tunecheck.contracts import Case, Episode, ScoreRecord, Suite, WorkflowConfig
from tunecheck.sandbox.model import ChatModel
from tunecheck.sandbox.runner import RunSettings, check_limits, run_episode
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode

logger = logging.getLogger(__name__)

# Settings that must match between the arms: all of them but the arm and its adapter.
PARITY_FIELDS = tuple(
    f.name for f in dataclasses.fields(RunSettings) if f.name not in ("arm", "adapter_revision")
)
# SuiteRun fields that belong to one arm; every other field must match between the arms.
_PER_ARM_FIELDS = ("settings", "started_at", "finished_at", "episodes", "scores")


def _hash(data: Any) -> str:
    """12 hex characters of SHA-256 over the JSON of the data, like a suite revision."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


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
) -> None:
    """Refuse loop ceilings below 1 and a negative error ceiling."""
    check_limits(max_turns, max_tool_calls)
    if max_error_episodes < 0:
        raise ValueError(f"max_error_episodes must be 0 or more, got {max_error_episodes}")


def _record_mismatches(
    run: "SuiteRun",
    episode: Episode,
    score: ScoreRecord,
) -> list[str]:
    """Fields where an episode or its score disagrees with the run that holds it."""
    settings = dataclasses.asdict(run.settings)
    expected = {k: v for k, v in settings.items() if k in Episode.model_fields}
    expected["episode_id"] = f"{run.run_id}-{run.settings.arm}-{episode.case_id}"
    expected["workflow"] = run.workflow
    wrong = [f"episode.{k}" for k, v in expected.items() if getattr(episode, k) != v]
    if f"{episode.workflow}@{episode.suite_revision}" != run.suite_ref:
        wrong.append("episode.suite_revision")
    if score.case_id != episode.case_id:
        wrong.append("score.case_id")
    if score.scorer_version != run.scorer_version:
        wrong.append("score.scorer_version")
    if score.episode_status != episode.status:
        wrong.append("score.episode_status")
    return wrong


def _append_partial(
    partial_path: Path,
    episode: Episode,
    score: ScoreRecord,
) -> None:
    """Append one finished case to the partial file as a JSON line."""
    line = {"episode": episode.model_dump(mode="json"), "score": score.model_dump(mode="json")}
    with partial_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _write_run(
    out_dir: Path,
    run: "SuiteRun",
) -> None:
    """Write <arm>.json under a temporary name first, so a failed write leaves no half file."""
    path = out_dir / f"{run.settings.arm}.json"
    temporary = out_dir / f"{run.settings.arm}.json.tmp"
    temporary.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)


def _check_scores(
    config: WorkflowConfig,
    suite: Suite,
    run: "SuiteRun",
) -> None:
    """Refuse a run of another suite or workflow version, or scores the code disagrees with."""
    if run.suite_ref != suite.ref:
        raise ValueError(f"{run.settings.arm} ran suite {run.suite_ref}, not {suite.ref}")
    if [e.case_id for e in run.episodes] != [c.case_id for c in suite.cases]:
        raise ValueError(f"{run.settings.arm} does not cover every case of {suite.ref} in order")
    if run.workflow_hash != _hash(config.model_dump(mode="json")):
        raise ValueError(f"{run.settings.arm} ran a different version of '{config.workflow}'")
    if run.scorer_version != SCORER_VERSION:
        raise ValueError(
            f"{run.settings.arm} was scored by {run.scorer_version}; this code scores with "
            f"{SCORER_VERSION}, so its scores cannot be checked"
        )
    for case, episode, score in zip(suite.cases, run.episodes, run.scores, strict=True):
        if score_episode(config, case, episode) != score:
            raise ValueError(
                f"the saved score of {episode.episode_id} is not what the scorer gives"
            )


class SuiteRun(BaseModel):
    """One arm run on one suite: its episodes and scores, and how it was run.

    Loading one checks that every episode and score agrees with the header.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    run_id: str
    suite_ref: str
    suite_frozen: bool
    workflow: str
    workflow_hash: str
    seed_state_hash: str
    settings: RunSettings
    max_turns: int
    max_tool_calls: int
    scorer_version: str
    expected_versions: list[str]
    started_at: datetime
    finished_at: datetime
    episodes: list[Episode]
    scores: list[ScoreRecord]

    @property
    def error_episodes(self) -> int:
        """Episodes that ended because the model, or the server behind it, failed."""
        return sum(episode.status == "error" for episode in self.episodes)

    @model_validator(mode="after")
    def _check_record(self) -> "SuiteRun":
        if [e.episode_id for e in self.episodes] != [s.episode_id for s in self.scores]:
            raise ValueError("episodes and scores must line up one to one, in the same order")
        case_ids = [e.case_id for e in self.episodes]
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("each case must run exactly once")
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

    Each RunSettings already checks its own adapter when built.

    Args:
        base: Settings for the base arm.
        candidate: Settings for the candidate arm.

    Raises:
        ValueError: If the arms are mislabeled or differ in a parity field.
    """
    if (base.arm, candidate.arm) != ("base", "candidate"):
        raise ValueError(f"arms are labeled {base.arm!r} and {candidate.arm!r}")
    differ = [f for f in PARITY_FIELDS if getattr(base, f) != getattr(candidate, f)]
    if differ:
        raise ValueError(
            f"base and candidate differ in {differ}; they must run in the same runtime, "
            "precision, and decoding settings, with only the adapter changed"
        )


class Comparison(BaseModel):
    """A base run and a candidate run of the same suite, run under the same conditions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: SuiteRun
    candidate: SuiteRun

    def pairs(self) -> list[tuple[str, ScoreRecord, ScoreRecord]]:
        """Each case id with its base score and its candidate score."""
        return [
            (b.case_id, b, c) for b, c in zip(self.base.scores, self.candidate.scores, strict=True)
        ]

    @model_validator(mode="after")
    def _check_same_conditions(self) -> "Comparison":
        base, candidate = self.base, self.candidate
        check_parity(base.settings, candidate.settings)
        shared = [f for f in SuiteRun.model_fields if f not in _PER_ARM_FIELDS]
        differ = [f for f in shared if getattr(base, f) != getattr(candidate, f)]
        if differ:
            raise ValueError(f"base and candidate runs differ in {differ}")
        if [s.case_id for s in base.scores] != [s.case_id for s in candidate.scores]:
            raise ValueError("base and candidate must cover the same cases in the same order")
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
    partial_path: Path | None = None,
) -> SuiteRun:
    """Run one model on every case of a suite and score each episode.

    Args:
        config: The workflow.
        suite: The suite to run. Checked against its revision first.
        seed_state: The workflow's seed state. Not modified.
        model_for_case: Returns a fresh model for each case (models may keep
            per-episode state, such as a served model's tool-call ids).
        settings: How the model is served, recorded on every episode.
        run_id: Id shared by both arms of a comparison; part of every episode id.
        max_turns: Hard ceiling on model turns per episode.
        max_tool_calls: Hard ceiling on tool calls per episode.
        max_error_episodes: Most episodes that may end in a model error. Past
            it the run raises instead of returning, since a failing server
            would otherwise look like a model that fails every case.
        partial_path: If given, a file that must not exist yet; each finished
            case is appended to it as a JSON line.

    Returns:
        The SuiteRun.

    Raises:
        ValueError: If the suite, a ceiling, or the partial file is unusable.
            Nothing has run yet.
        RuntimeError: If more than max_error_episodes episodes ended in a
            model error. The partial file keeps them.
    """
    _check_suite(config, suite)
    _check_ceilings(max_turns, max_tool_calls, max_error_episodes)
    if partial_path is not None:
        if partial_path.exists():
            raise ValueError(f"{partial_path} already holds an earlier attempt; move it first")
        partial_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    episodes, scores = [], []
    for case in suite.cases:
        episode = run_episode(
            config=config,
            case=case,
            seed_state=seed_state,
            model=model_for_case(case),
            settings=settings,
            suite_revision=suite.revision,
            episode_id=f"{run_id}-{settings.arm}-{case.case_id}",
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
        )
        score = score_episode(config, case, episode)
        episodes.append(episode)
        scores.append(score)
        if partial_path is not None:
            _append_partial(partial_path, episode, score)
    run = SuiteRun(
        run_id=run_id,
        suite_ref=suite.ref,
        suite_frozen=suite.frozen,
        workflow=config.workflow,
        workflow_hash=_hash(config.model_dump(mode="json")),
        seed_state_hash=_hash(seed_state),
        settings=settings,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        scorer_version=SCORER_VERSION,
        expected_versions=sorted({case.expected.computed_by for case in suite.cases}),
        started_at=started_at,
        finished_at=datetime.now(UTC),
        episodes=episodes,
        scores=scores,
    )
    errors = run.error_episodes
    logger.info(f"{run_id} {settings.arm}: {len(episodes)} episodes, {errors} model errors")
    if errors > max_error_episodes:
        raise RuntimeError(
            f"{run_id} {settings.arm}: {errors} of {len(episodes)} episodes ended in a model "
            f"error, more than max_error_episodes={max_error_episodes}; check the model server"
        )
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
    out_dir: Path | None = None,
) -> Comparison:
    """Run the base and the candidate on the same suite under the same conditions.

    Everything after seed_state is passed by name, so the two arms cannot be
    swapped by position.

    Args:
        config: The workflow.
        suite: The suite both arms run.
        seed_state: The workflow's seed state, shared by both arms.
        base_model_for_case: Returns a fresh base model for each case.
        candidate_model_for_case: Returns a fresh candidate model for each case.
        base_settings: Base arm settings.
        candidate_settings: Candidate arm settings; may differ only in the adapter.
        run_id: Id for this comparison, shared by both arms.
        max_turns: Hard ceiling on model turns per episode, for both arms.
        max_tool_calls: Hard ceiling on tool calls per episode, for both arms.
        max_error_episodes: Most episodes per arm that may end in a model error.
        out_dir: If given, a new folder (it must not exist yet) for base.json and
            candidate.json, with partial files while each arm runs.

    Returns:
        The Comparison.

    Raises:
        ValueError: If the arms, the suite, or a ceiling is unusable. Checked
            before out_dir is created or any episode runs.
        RuntimeError: If an arm has more than max_error_episodes model errors.
            That arm's partial file stays in out_dir.
    """
    check_parity(base_settings, candidate_settings)
    _check_suite(config, suite)
    _check_ceilings(max_turns, max_tool_calls, max_error_episodes)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier run.
    runs = {}
    for settings, model_for_case in (
        (base_settings, base_model_for_case),
        (candidate_settings, candidate_model_for_case),
    ):
        partial = out_dir / f"{settings.arm}.partial.jsonl" if out_dir else None
        run = run_suite(
            config,
            suite,
            seed_state,
            model_for_case,
            settings,
            run_id,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_error_episodes=max_error_episodes,
            partial_path=partial,
        )
        if out_dir is not None:
            _write_run(out_dir, run)
            partial.unlink()
        runs[settings.arm] = run
    return Comparison(base=runs["base"], candidate=runs["candidate"])


def load_comparison(
    out_dir: Path,
    config: WorkflowConfig,
    suite: Suite,
) -> Comparison:
    """Load a comparison written by compare(out_dir=...) and check it against the code.

    Every saved score is recomputed from its episode, so an edited score or a
    run of another suite or workflow version is refused.

    Args:
        out_dir: The folder holding base.json and candidate.json.
        config: The workflow both arms ran.
        suite: The suite both arms ran.

    Returns:
        The validated Comparison.
    """
    _check_suite(config, suite)
    runs = {
        arm: SuiteRun.model_validate_json((out_dir / f"{arm}.json").read_text(encoding="utf-8"))
        for arm in ("base", "candidate")
    }
    comparison = Comparison(base=runs["base"], candidate=runs["candidate"])
    for run in (comparison.base, comparison.candidate):
        _check_scores(config, suite, run)
    return comparison
