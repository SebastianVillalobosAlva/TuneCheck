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

Every saved run carries episodes_sha256 (decision record 0007, pull request B),
checked when the run is read, so an episode edited since the run was saved is
refused before any scoring, whether or not the scorer version changed. A re-scored
run keeps the same episodes_sha256, since its episodes are unchanged;
rescore_comparison asserts it. The digest is saved in the file it protects, so it
catches a mistake or a mix-up, not someone who edits the episodes and recomputes it.
The older check also stays: when every version the run records (scorer,
expected-outcome rules, suite revision) equals today's, a re-score must change no
score, and if it would, the run is refused as edited since it was saved.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tunecheck.contracts import Episode, Suite, WorkflowConfig
from tunecheck.sandbox.comparison import (
    SavedComparison,
    SuiteRun,
    check_schema_version,
    save_run,
    saved_run_conditions,
)
from tunecheck.sandbox.conditions import differences
from tunecheck.sandbox.run_checks import RUN_CHECK_SUFFIX, require_passed_checks
from tunecheck.sandbox.scorer import SCORER_VERSION, score_episode


class _Absent:
    """Marks a score field that one of the two records does not have."""

    def __repr__(self) -> str:
        return "<absent>"


ABSENT = _Absent()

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
    """Every score field whose value changed, added, or removed. A missing side is ABSENT."""
    names = sorted((old.keys() | new.keys()) - _NOT_A_SCORE)
    return [
        ScoreChange(new["episode_id"], name, old.get(name, ABSENT), new.get(name, ABSENT))
        for name in names
        if old.get(name, ABSENT) != new.get(name, ABSENT)
    ]


def _refuse_edited(
    path: Path,
    saved_versions: set[str | None],
    changes: list[ScoreChange],
) -> None:
    """Refuse a re-score that changes scores when no recorded version differs from today's."""
    if saved_versions != {SCORER_VERSION} or not changes:
        return
    ids = sorted({change.episode_id for change in changes})
    raise ValueError(
        f"{path} records the same versions as this code, so a re-score must change nothing, "
        f"but it would change episodes {ids}: the episodes or scores were edited since "
        "the run was saved"
    )


def rescore_run(
    path: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> tuple[SuiteRun, list[ScoreChange]]:
    """Re-score one saved arm with today's scorer. The file is not changed.

    The saved episodes must match the episodes_sha256 saved with them, so an
    episode edited since the run was saved is refused even after a real scorer
    bump. The re-scored run keeps the same episodes_sha256. With every recorded
    version equal to today's, any change at all in the scores is refused too.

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
            seed state, rule version, or limits. Also if the run is saved
            under another schema version, its episodes do not match its
            episodes_sha256, or it records the same scorer version as today's
            and a re-score would still change a score: the episodes or scores
            were edited since it was saved.
    """
    suite.verify()
    raw = path.read_bytes()
    check_schema_version(raw, str(path))
    data = json.loads(raw)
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
    now = saved_run_conditions(config, suite, seed_state, run)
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
    saved_versions = {data["scorer_version"]} | {
        score.get("scorer_version") for score in old_scores
    }
    _refuse_edited(path, saved_versions, changes)
    return run, changes


def rescore_comparison(
    out_dir: Path,
    new_out_dir: Path,
    config: WorkflowConfig,
    suite: Suite,
    seed_state: dict,
) -> tuple[SavedComparison, dict[str, list[ScoreChange]]]:
    """Re-score both arms of a saved comparison into a new folder. The old one is not changed.

    Limit: as in rescore_run, after a real scorer or expected-outcome bump this
    cannot tell an edited episode from a scoring change. A folder that holds
    pairing.json (a saved-base comparison) is refused, because the new folder
    would not load without it. A folder with a run check (a "<name>-check.json"
    another section wrote) that is not "passed" is refused, and passed check
    files are copied unchanged into the new folder, so it still carries them.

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
        ValueError: As in rescore_run, for either arm, before anything is written;
            also if out_dir holds pairing.json or a run check that is not "passed".
        FileExistsError: If new_out_dir exists. Nothing is overwritten.
    """
    if (out_dir / "pairing.json").exists():
        raise ValueError(
            f"{out_dir} holds pairing.json: re-scoring a saved-base comparison is not supported yet"
        )
    require_passed_checks(out_dir)
    rescored = {
        arm: rescore_run(out_dir / f"{arm}.json", config, suite, seed_state)
        for arm in ("base", "candidate")
    }
    for arm, (run, _) in rescored.items():
        saved = json.loads((out_dir / f"{arm}.json").read_bytes())["episodes_sha256"]
        if run.episodes_sha256 != saved:  # Cannot happen unless the episodes changed.
            raise ValueError(
                f"re-scoring {arm} changed its episodes_sha256: {saved} -> {run.episodes_sha256}"
            )
    comparison = SavedComparison(base=rescored["base"][0], candidate=rescored["candidate"][0])
    new_out_dir.mkdir(parents=True)
    for arm, (run, _) in rescored.items():
        save_run(new_out_dir / f"{arm}.json", run)
    for name in require_passed_checks(out_dir):
        shutil.copyfile(
            out_dir / f"{name}{RUN_CHECK_SUFFIX}", new_out_dir / f"{name}{RUN_CHECK_SUFFIX}"
        )
    return comparison, {arm: changes for arm, (_, changes) in rescored.items()}
