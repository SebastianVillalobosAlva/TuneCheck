"""Re-score saved episodes with today's scorer, and say exactly what changed.

The evals design (PR #16) freezes the scorer before real candidates run. If it
changes later, the saved episodes are re-scored, not rerun, and both the
original and the re-scored numbers are reported. rescore_run does the
re-scoring for one saved arm; rescore_comparison does it for a comparison
folder. Each writes new files and never touches the originals, and each returns
every score field that changed, for the log in evals/dataset/README.md.

Only the scorer may differ. The episodes must have run on this suite (same
cases, same revision), this workflow config, and this seed state: a changed
workflow config, wording included, means the episodes ran under other
instructions and need a rerun, not a re-score. The recorded prompt hashes are
kept as they were, since they say what the model was shown.

A saved run is read from its JSON with its old scores set aside, so a run whose
score records have an older shape can still be re-scored.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tunecheck.contracts import Episode, Suite, WorkflowConfig
from tunecheck.sandbox.comparison import SavedComparison, SuiteRun, save_run
from tunecheck.sandbox.conditions import differences, run_conditions
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode

# What a re-score may change. Prompt hashes stay as recorded: they say what was shown.
_MAY_DIFFER = frozenset({"scorer_version", "prompt_hashes"})
_NOT_A_SCORE = frozenset({"schema_version", "scorer_version"})


@dataclass(frozen=True)
class ScoreChange:
    """One score field that a re-score changed."""

    episode_id: str
    field: str
    before: Any
    after: Any

    def __str__(self) -> str:
        return f"{self.episode_id}: {self.field} {self.before!r} -> {self.after!r}"


def _changes(
    old: dict[str, Any],
    new: dict[str, Any],
) -> list[ScoreChange]:
    """Fields both records have, whose value changed. Fields only one record has are left out."""
    shared = sorted((old.keys() & new.keys()) - _NOT_A_SCORE)
    return [
        ScoreChange(new["episode_id"], name, old[name], new[name])
        for name in shared
        if old[name] != new[name]
    ]


def rescore_run(
    path: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> tuple[SuiteRun, list[ScoreChange]]:
    """Re-score one saved arm with today's scorer. The file is not changed.

    Args:
        path: A run written by save_run or compare.
        config: The workflow it ran.
        suite: The suite it ran.
        seed_state: The seed state it started from.

    Returns:
        The re-scored run, under today's SCORER_VERSION, and every score field
        that changed, in episode order.

    Raises:
        ValueError: If the run is not a whole, consistent run of this suite, or
            it differs from what this code would run in anything but the scorer
            version and prompt hashes: another suite revision, workflow config,
            seed state, rule version, or limits.
    """
    suite.verify()
    data = json.loads(path.read_text(encoding="utf-8"))
    old_scores = data.pop("scores")
    episodes = [Episode.model_validate(e) for e in data["episodes"]]
    cases = {case.case_id: case for case in suite.cases}
    unknown = sorted({e.case_id for e in episodes} - cases.keys())
    if unknown:
        raise ValueError(f"{path} has episodes for cases not in {suite.ref}: {unknown}")
    scores = [score_episode(config, cases[e.case_id], e) for e in episodes]
    run = SuiteRun.model_validate(
        data | {"scorer_version": SCORER_VERSION, "scores": [s.model_dump() for s in scores]}
    )
    now = run_conditions(
        config, suite, seed_state, run.settings, run.run_id, run.max_turns, run.max_tool_calls
    )
    differ = [name for name in differences(run, now) if name not in _MAY_DIFFER]
    if differ:
        raise ValueError(
            f"{path} ran under other conditions than this code gives, in {differ}; "
            "only the scorer may differ, so rerun it instead"
        )
    if len(old_scores) != len(scores):
        raise ValueError(f"{path} has {len(old_scores)} scores for {len(scores)} episodes")
    changes = [
        change
        for old, new in zip(old_scores, scores, strict=True)
        for change in _changes(old, new.model_dump(mode="json"))
    ]
    return run, changes


def rescore_comparison(
    out_dir: Path,
    new_out_dir: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> tuple[SavedComparison, dict[str, list[ScoreChange]]]:
    """Re-score both arms of a saved comparison into a new folder. The old one is not changed.

    Args:
        out_dir: The folder compare wrote, with base.json and candidate.json.
        new_out_dir: A new folder for the re-scored base.json and candidate.json.
        config: The workflow both arms ran.
        suite: The suite both arms ran.
        seed_state: The seed state both arms started from.

    Returns:
        The re-scored comparison, read as saved (load_comparison checks it
        against this code, prompts included), and the changes for each arm.

    Raises:
        ValueError: As in rescore_run, for either arm, before anything is written.
        FileExistsError: If new_out_dir exists. Nothing is overwritten.
    """
    rescored = {
        arm: rescore_run(out_dir / f"{arm}.json", config, suite, seed_state)
        for arm in ("base", "candidate")
    }
    comparison = SavedComparison(base=rescored["base"][0], candidate=rescored["candidate"][0])
    new_out_dir.mkdir(parents=True)
    for arm, (run, _) in rescored.items():
        save_run(new_out_dir / f"{arm}.json", run)
    return comparison, {arm: changes for arm, (_, changes) in rescored.items()}
