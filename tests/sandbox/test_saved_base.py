"""compare_with_saved_base: every candidate is compared with one base run saved once.

Eval 2 reads one base run, so each candidate must be paired with that run, not a
fresh base. These tests save a base once, compare two candidates with it, and
check that the folders load like compare's, share one base digest, and refuse a
candidate.json, base.json, or pairing.json that does not belong.
"""

import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tunecheck.contracts import Case, Episode, Message, Suite, ToolSpec, WorkflowConfig
from tunecheck.sandbox import (
    ChatModel,
    Comparison,
    ModelServerError,
    ModelTurn,
    ServerErrorLimitReached,
    compare_with_saved_base,
    episodes_digest,
    load_comparison,
    load_draft_suite,
    read_comparison_unchecked,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, naive_calls, scripted_agent

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")
Factory = Callable[[Case], ChatModel]


class _ServerDown:
    """A model whose server is gone, and says so."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise ModelServerError("connection refused")


@pytest.fixture
def suite() -> Suite:
    return load_draft_suite("customer_support_v1")


def _ideal(seed: dict[str, Any], calls: list[str] | None = None) -> Factory:
    def factory(case: Case) -> ChatModel:
        if calls is not None:
            calls.append(case.case_id)
        return scripted_agent(case, ideal_calls(seed, case))

    return factory


def _naive(config: WorkflowConfig) -> Factory:
    return lambda case: scripted_agent(case, naive_calls(config, case))


def _saved_base(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    path: Path,
) -> Path:
    """Run the ideal base once and save it, as eval 2's key holder does."""
    save_run(path, run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "base-run"))
    return path


def _against(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    base_path: Path,
    out_dir: Path,
    **changes: Any,
) -> Comparison:
    arguments = {
        "base_path": base_path,
        "candidate_model_for_case": _ideal(seed),
        "candidate_settings": CANDIDATE,
        "run_id": f"cand-{out_dir.name}",
        "out_dir": out_dir,
    } | changes
    return compare_with_saved_base(config, suite, seed, **arguments)


def test_two_candidates_share_one_saved_base(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    calls: list[str] = []
    regressed = _against(
        config, suite, seed, base_path, tmp_path / "a", candidate_model_for_case=_naive(config)
    )
    unchanged = _against(
        config, suite, seed, base_path, tmp_path / "b", candidate_model_for_case=_ideal(seed, calls)
    )

    assert len(calls) == 25  # Only the candidate ran; the base was not run again.
    for out_dir, comparison in ((tmp_path / "a", regressed), (tmp_path / "b", unchanged)):
        assert comparison.reuses_saved_base
        assert (out_dir / "base.json").read_bytes() == base_path.read_bytes()
        loaded = load_comparison(out_dir, config, suite, seed)
        assert loaded.reuses_saved_base
        assert loaded.base.scores == comparison.base.scores
        assert loaded.candidate.run_id == f"cand-{out_dir.name}"
    passed = [sum(c.task_success for _, _, c in cmp.pairs()) for cmp in (regressed, unchanged)]
    assert passed == [12, 25]  # The naive agent fails the 13 trap cases.


def test_an_unrelated_candidate_is_still_refused_without_the_flag(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    base = run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "base-run")
    candidate = run_suite(config, suite, seed, _ideal(seed), CANDIDATE, "other-run")
    with pytest.raises(ValidationError, match="run_id"):
        Comparison(base=base, candidate=candidate)
    same = run_suite(config, suite, seed, _ideal(seed), CANDIDATE, "base-run")
    with pytest.raises(ValidationError, match="its own run_id"):
        Comparison(base=base, candidate=same, reuses_saved_base=True)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"candidate_settings": dataclasses.replace(CANDIDATE, precision="fp8")}, "precision"),
        (
            {"candidate_settings": dataclasses.replace(CANDIDATE, prompt_variant="do_as_asked")},
            "prompt_variant",
        ),
        ({"run_id": "base-run"}, "the base run's"),
        ({"max_error_episodes": -1}, "max_error_episodes"),
        ({"max_server_errors_per_case": -1}, "max_server_errors_per_case"),
        ({"max_base_error_episodes": -1}, "max_base_error_episodes must be 0 or more"),
    ],
)
def test_bad_arguments_are_refused_before_anything_runs(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    changes: dict[str, Any],
    match: str,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    calls: list[str] = []
    with pytest.raises(ValueError, match=match):
        _against(
            config,
            suite,
            seed,
            base_path,
            tmp_path / "c",
            **({"candidate_model_for_case": _ideal(seed, calls)} | changes),
        )
    assert calls == []
    assert not (tmp_path / "c").exists()


def test_a_saved_base_that_is_not_a_base_or_was_edited_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate-as-base.json"
    save_run(candidate_path, run_suite(config, suite, seed, _ideal(seed), CANDIDATE, "x"))
    with pytest.raises(ValueError, match="arms are labeled"):
        _against(config, suite, seed, candidate_path, tmp_path / "c")

    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    saved = json.loads(base_path.read_text())
    saved["scores"][0]["task_success"] = not saved["scores"][0]["task_success"]
    base_path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="not what the scorer gives"):
        _against(config, suite, seed, base_path, tmp_path / "d")
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()


def test_a_folder_with_a_file_that_does_not_belong_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    _against(config, suite, seed, base_path, tmp_path / "a")
    _against(config, suite, seed, base_path, tmp_path / "b")
    folder = tmp_path / "a"

    # Another candidate's run, moved in by mistake: same conditions, other run id.
    original = (folder / "candidate.json").read_bytes()
    (folder / "candidate.json").write_bytes((tmp_path / "b" / "candidate.json").read_bytes())
    with pytest.raises(ValueError, match="candidate_run_id"):
        read_comparison_unchecked(folder)
    (folder / "candidate.json").write_bytes(original)

    # Another base run under the same conditions.
    other = _saved_base(config, suite, seed, tmp_path / "other.json")
    other_run = json.loads(other.read_text())
    other_run["run_id"] = "base-2"
    for i, episode in enumerate(other_run["episodes"]):
        episode["episode_id"] = other_run["scores"][i]["episode_id"] = episode[
            "episode_id"
        ].replace("base-run", "base-2")
    other_run["episodes_sha256"] = episodes_digest(
        [Episode.model_validate(e) for e in other_run["episodes"]]
    )
    (folder / "base.json").write_text(json.dumps(other_run))
    with pytest.raises(ValueError, match="base_run_id"):
        read_comparison_unchecked(folder)
    (folder / "base.json").write_bytes(base_path.read_bytes())

    # Without pairing.json, two run ids are two unrelated runs.
    (folder / "pairing.json").unlink()
    with pytest.raises(ValueError, match="run_id"):
        load_comparison(folder, config, suite, seed)


def test_a_candidate_stopped_by_the_server_resumes(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    out_dir = tmp_path / "c"
    down_at = suite.cases[10].case_id

    def flaky(case: Case) -> ChatModel:
        return _ServerDown() if case.case_id == down_at else _ideal(seed)(case)

    with pytest.raises(ModelServerError):
        _against(config, suite, seed, base_path, out_dir, candidate_model_for_case=flaky)
    with pytest.raises(FileExistsError):
        _against(config, suite, seed, base_path, out_dir)

    calls: list[str] = []
    resumed = _against(
        config,
        suite,
        seed,
        base_path,
        out_dir,
        candidate_model_for_case=_ideal(seed, calls),
        resume=True,
    )
    assert calls == [case.case_id for case in suite.cases[10:]]
    assert resumed.reuses_saved_base
    assert (
        load_comparison(out_dir, config, suite, seed).candidate.scores == resumed.candidate.scores
    )


def test_resuming_against_another_base_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    out_dir = tmp_path / "c"
    _against(config, suite, seed, base_path, out_dir)
    other = tmp_path / "other.json"
    save_run(other, run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "base-2"))
    with pytest.raises(ValueError, match="differs from what this comparison would write"):
        _against(config, suite, seed, other, out_dir, resume=True)


def test_a_base_and_candidate_on_a_prompt_not_for_comparing_are_refused_first(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Parity passes when both arms are on do_as_asked, so the prompt rule must refuse first."""
    base_path = tmp_path / "base.json"
    asked = dataclasses.replace(FAKE_BASE, prompt_variant="do_as_asked")
    save_run(base_path, run_suite(config, suite, seed, _ideal(seed), asked, "base-run"))
    calls: list[str] = []
    with pytest.raises(ValueError, match="not for comparing arms"):
        _against(
            config,
            suite,
            seed,
            base_path,
            tmp_path / "c",
            candidate_model_for_case=_ideal(seed, calls),
            candidate_settings=dataclasses.replace(CANDIDATE, prompt_variant="do_as_asked"),
        )
    assert calls == []
    assert not (tmp_path / "c").exists()


class _Dead:
    """A model that fails on every turn, so its episode ends in status error."""

    def respond(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        raise RuntimeError("boom")


def _base_with_errors(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    path: Path,
    errors: int,
) -> Path:
    """Save a base run whose first `errors` cases ended in a model error."""
    dead = {case.case_id for case in suite.cases[:errors]}

    def factory(case: Case) -> ChatModel:
        return _Dead() if case.case_id in dead else _ideal(seed)(case)

    run = run_suite(config, suite, seed, factory, FAKE_BASE, "base-run", max_error_episodes=errors)
    save_run(path, run)
    return path


def test_a_saved_base_with_model_errors_is_refused_unless_allowed(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    """An errored base case cannot show a regression, so the base is refused by default."""
    base_path = _base_with_errors(config, suite, seed, tmp_path / "base.json", 3)
    calls: list[str] = []
    for limit in (0, 2):
        with pytest.raises(ValueError, match=r"3 of 25 episodes ended in a model error"):
            _against(
                config,
                suite,
                seed,
                base_path,
                tmp_path / "c",
                candidate_model_for_case=_ideal(seed, calls),
                max_base_error_episodes=limit,
            )
    assert calls == []
    assert not (tmp_path / "c").exists()

    allowed = _against(config, suite, seed, base_path, tmp_path / "c", max_base_error_episodes=3)
    assert allowed.base.error_episodes == 3
    assert load_comparison(tmp_path / "c", config, suite, seed).base.error_episodes == 3


def test_the_bytes_checked_are_the_bytes_copied_and_hashed(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A base file swapped for another valid run after it is read must not reach the folder."""
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    swap = tmp_path / "swap.json"
    save_run(swap, run_suite(config, suite, seed, _ideal(seed), FAKE_BASE, "base-2"))
    original = base_path.read_bytes()
    real_read_bytes = Path.read_bytes
    reads: list[int] = []

    def read_then_swap(self: Path) -> bytes:
        data = real_read_bytes(self)
        if self == base_path:
            reads.append(1)
            base_path.write_bytes(real_read_bytes(swap))  # The file changes after this read.
        return data

    monkeypatch.setattr(Path, "read_bytes", read_then_swap)
    out_dir = tmp_path / "c"
    comparison = _against(config, suite, seed, base_path, out_dir)
    monkeypatch.undo()

    assert len(reads) == 1  # The file is read once.
    assert comparison.base.run_id == "base-run"
    assert (out_dir / "base.json").read_bytes() == original
    pairing = json.loads((out_dir / "pairing.json").read_text())
    assert pairing["base_sha256"] == hashlib.sha256(original).hexdigest()
    assert pairing["base_run_id"] == "base-run"
    assert load_comparison(out_dir, config, suite, seed).base.run_id == "base-run"


def test_a_base_that_fails_its_check_leaves_no_folder(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = tmp_path / "base.json"
    base_path.write_bytes(b"not a run")
    with pytest.raises(ValidationError):
        _against(config, suite, seed, base_path, tmp_path / "c")
    assert not (tmp_path / "c").exists()


def test_a_case_the_server_keeps_failing_is_not_sent_again_past_the_cap(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_path = _saved_base(config, suite, seed, tmp_path / "base.json")
    out_dir = tmp_path / "c"
    down_at = suite.cases[10].case_id

    def flaky(case: Case) -> ChatModel:
        return _ServerDown() if case.case_id == down_at else _ideal(seed)(case)

    def attempt(**changes: Any) -> None:
        _against(config, suite, seed, base_path, out_dir, candidate_model_for_case=flaky, **changes)

    with pytest.raises(ModelServerError):
        attempt(max_server_errors_per_case=1)
    with pytest.raises(ServerErrorLimitReached, match="max_server_errors_per_case=1"):
        attempt(max_server_errors_per_case=1, resume=True)
    with pytest.raises(ModelServerError):  # A higher cap sends the case once more.
        attempt(max_server_errors_per_case=3, resume=True)
