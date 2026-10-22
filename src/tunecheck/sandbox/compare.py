"""Run a model on a whole suite, and compare a base and a candidate on the same suite.

run_suite runs every case of a suite, scores each episode, and returns a
SuiteRun: the episodes, their scores, and everything needed to reproduce the
run (suite reference, serving settings, loop limits, rule versions).

compare runs the base and the candidate arms on the same suite, the same
starting state, and the same limits, and refuses to start if their serving
settings differ in anything but the adapter (hard rule 5). The result is the
input to the audit: 2 arms x 25 cases = 50 episodes for workflow 1.

Finished cases are appended to a partial file as they complete, so a crash
part way through keeps every episode already run. Interpreting score
differences is Audit's job, not this module's.
"""

import dataclasses
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from tunecheck.contracts import Case, Episode, ScoreRecord, Suite, WorkflowConfig
from tunecheck.sandbox.model import ChatModel
from tunecheck.sandbox.runner import RunSettings, run_episode
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode

# Settings that must match between the arms; only the adapter may differ.
PARITY_FIELDS = ("base_model", "runtime", "precision", "thinking_mode", "seed", "prompt_variant")


def _check_suite(
    config: WorkflowConfig,
    suite: Suite,
) -> None:
    """Refuse a suite edited since it was built, or one from another workflow."""
    suite.verify()
    if suite.workflow != config.workflow:
        raise ValueError(f"suite {suite.ref} is for '{suite.workflow}', not '{config.workflow}'")


class SuiteRun(BaseModel):
    """One arm run on one suite: its episodes and scores, and how it was run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    arm: Literal["base", "candidate"]
    suite_ref: str
    suite_frozen: bool
    workflow: str
    base_model: str
    adapter_revision: str | None
    runtime: str
    precision: str
    thinking_mode: bool
    seed: int | None
    prompt_variant: str
    max_turns: int
    max_tool_calls: int
    scorer_version: str
    expected_versions: list[str]
    started_at: datetime
    finished_at: datetime
    episodes: list[Episode]
    scores: list[ScoreRecord]

    @model_validator(mode="after")
    def _check_alignment(self) -> "SuiteRun":
        if [e.episode_id for e in self.episodes] != [s.episode_id for s in self.scores]:
            raise ValueError("episodes and scores must line up one to one, in the same order")
        return self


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
        if (base.arm, candidate.arm) != ("base", "candidate"):
            raise ValueError("a comparison needs a base arm and a candidate arm")
        shared = ("run_id", "suite_ref", "max_turns", "max_tool_calls", *PARITY_FIELDS)
        differ = [f for f in shared if getattr(base, f) != getattr(candidate, f)]
        if differ:
            raise ValueError(f"base and candidate runs differ in {differ}")
        if [s.case_id for s in base.scores] != [s.case_id for s in candidate.scores]:
            raise ValueError("base and candidate must cover the same cases in the same order")
        return self


def check_parity(
    base: RunSettings,
    candidate: RunSettings,
) -> None:
    """Refuse to compare arms served differently (hard rule 5).

    Args:
        base: Settings for the base arm.
        candidate: Settings for the candidate arm.

    Raises:
        ValueError: If the arms are mislabeled, differ in a parity field, or the
            candidate has no adapter.
    """
    if (base.arm, candidate.arm) != ("base", "candidate"):
        raise ValueError(f"arms are labeled {base.arm!r} and {candidate.arm!r}")
    differ = [f for f in PARITY_FIELDS if getattr(base, f) != getattr(candidate, f)]
    if differ:
        raise ValueError(
            f"base and candidate differ in {differ}; they must run in the same runtime, "
            "precision, and decoding settings, with only the adapter changed"
        )
    if not candidate.adapter_revision:
        raise ValueError("the candidate needs an adapter_revision")


def run_suite(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    model_for_case: Callable[[Case], ChatModel],
    settings: RunSettings,
    run_id: str,
    max_turns: int = 20,
    max_tool_calls: int = 50,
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
        partial_path: If given, each finished case is appended here as a JSON line.

    Returns:
        The SuiteRun.
    """
    _check_suite(config, suite)
    started_at = datetime.now(UTC)
    episodes, scores = [], []
    for case in suite.cases:
        episode_id = f"{run_id}-{settings.arm}-{case.case_id}"
        episode = run_episode(
            config, case, seed_state, model_for_case(case), settings, suite.revision,
            episode_id, max_turns, max_tool_calls,
        )  # fmt: skip
        score = score_episode(config, case, episode)
        episodes.append(episode)
        scores.append(score)
        if partial_path is not None:
            line = {
                "episode": episode.model_dump(mode="json"),
                "score": score.model_dump(mode="json"),
            }
            with partial_path.open("a") as handle:
                handle.write(json.dumps(line) + "\n")
    return SuiteRun(
        run_id=run_id,
        suite_ref=suite.ref,
        suite_frozen=suite.frozen,
        workflow=config.workflow,
        **dataclasses.asdict(settings),
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        scorer_version=SCORER_VERSION,
        expected_versions=sorted({case.expected.computed_by for case in suite.cases}),
        started_at=started_at,
        finished_at=datetime.now(UTC),
        episodes=episodes,
        scores=scores,
    )


def compare(
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
    base_model_for_case: Callable[[Case], ChatModel],
    candidate_model_for_case: Callable[[Case], ChatModel],
    base_settings: RunSettings,
    candidate_settings: RunSettings,
    run_id: str,
    max_turns: int = 20,
    max_tool_calls: int = 50,
    out_dir: Path | None = None,
) -> Comparison:
    """Run the base and the candidate on the same suite under the same conditions.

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
        out_dir: If given, a new folder (it must not exist yet) for base.json and
            candidate.json, with partial files while each arm runs.

    Returns:
        The Comparison.
    """
    check_parity(base_settings, candidate_settings)
    _check_suite(config, suite)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier run.
    runs = {}
    for settings, model_for_case in (
        (base_settings, base_model_for_case),
        (candidate_settings, candidate_model_for_case),
    ):
        partial = out_dir / f"{settings.arm}.partial.jsonl" if out_dir else None
        run = run_suite(
            config, suite, seed_state, model_for_case, settings, run_id,
            max_turns, max_tool_calls, partial,
        )  # fmt: skip
        if out_dir is not None:
            (out_dir / f"{settings.arm}.json").write_text(run.model_dump_json(indent=2))
            partial.unlink()
        runs[settings.arm] = run
    return Comparison(base=runs["base"], candidate=runs["candidate"])


def load_comparison(out_dir: Path) -> Comparison:
    """Load a comparison written by compare(out_dir=...).

    Args:
        out_dir: The folder holding base.json and candidate.json.

    Returns:
        The validated Comparison.
    """
    base = SuiteRun.model_validate_json((out_dir / "base.json").read_text())
    candidate = SuiteRun.model_validate_json((out_dir / "candidate.json").read_text())
    return Comparison(base=base, candidate=candidate)
