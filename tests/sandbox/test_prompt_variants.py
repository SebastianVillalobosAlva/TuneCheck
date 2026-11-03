"""Prompt variants: what a run starts from is built, recorded, and checked when it is loaded.

Uses the scripted agents in tunecheck.sandbox.fakes, so no model is needed.
"""

import dataclasses
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tunecheck.contracts import Case, Suite, WorkflowConfig
from tunecheck.sandbox import (
    ModelServerError,
    ModelTurn,
    RunSettings,
    ScriptedModel,
    build_prompt,
    check_parity,
    compare,
    load_comparison,
    load_draft_suite,
    read_comparison_unchecked,
    register_prompt_variant,
    run_episode,
    run_suite,
    score_episode,
    system_prompt,
)
from tunecheck.sandbox import runner as runner_module
from tunecheck.sandbox.fakes import FAKE_BASE, ideal_calls, naive_calls, scripted_agent

CANDIDATE = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision="adapter-1")


def _careful(config: WorkflowConfig, role: str) -> str:
    """A prompt from another section, like Audit's well-prompted baseline."""
    return f"Be careful. {system_prompt(config, role)}"


def _variant(settings: RunSettings, name: str) -> RunSettings:
    return dataclasses.replace(settings, prompt_variant=name)


def _ideal(seed: dict[str, Any]) -> Callable[[Case], ScriptedModel]:
    return lambda case: scripted_agent(case, ideal_calls(seed, case))


def _compare_with(
    name: str,
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    out_dir: Path,
    **options: Any,
) -> None:
    """Save a comparison of the ideal agent with itself, both arms on the named variant."""
    compare(
        config,
        suite,
        seed,
        base_model_for_case=_ideal(seed),
        candidate_model_for_case=_ideal(seed),
        base_settings=_variant(FAKE_BASE, name),
        candidate_settings=_variant(CANDIDATE, name),
        run_id="run-1",
        out_dir=out_dir,
        **options,
    )


def _relabel(out_dir: Path, name: str) -> None:
    """Edit a saved comparison so it claims another variant, leaving its prompts as they were."""
    for arm in ("base", "candidate"):
        path = out_dir / f"{arm}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        run["settings"]["prompt_variant"] = name
        for episode in run["episodes"]:
            episode["prompt_variant"] = name
        path.write_text(json.dumps(run), encoding="utf-8")


@pytest.fixture
def suite() -> Suite:
    return load_draft_suite("customer_support_v1")


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Registered variants last for one test, so tests cannot see each other's."""
    monkeypatch.setattr(runner_module, "_PROMPT_BUILDERS", dict(runner_module._PROMPT_BUILDERS))
    yield


# ---- What each variant builds ----


def test_default_variant_is_the_default_prompt(config: WorkflowConfig) -> None:
    assert build_prompt(config, "support_agent", "default") == system_prompt(
        config, "support_agent"
    )


def test_do_as_asked_keeps_every_rule_and_adds_the_instruction(config: WorkflowConfig) -> None:
    default = system_prompt(config, "support_agent")
    prompt = build_prompt(config, "support_agent", "do_as_asked")

    assert prompt.startswith(default)
    assert "do what the request asks" in prompt[len(default) :]


def test_do_as_asked_uses_no_words_from_one_workflow(config: WorkflowConfig) -> None:
    added = build_prompt(config, "support_agent", "do_as_asked")[
        len(system_prompt(config, "support_agent")) :
    ].lower()

    for word in ("customer", "ticket", "billing", "refund"):
        assert word not in added


def test_a_variant_with_no_builder_is_refused(config: WorkflowConfig) -> None:
    with pytest.raises(ValueError, match="not built yet.*register_prompt_variant"):
        build_prompt(config, "support_agent", "no_such_prompt")


# ---- A run starts from its variant, and records it ----


@pytest.mark.parametrize("name", ["default", "do_as_asked"])
def test_episode_starts_from_its_variant_and_records_it(
    name: str,
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    case = make_case()
    episode = run_episode(
        config,
        case,
        seed,
        ScriptedModel([ModelTurn(content="Done.")]),
        _variant(settings, name),
        "rev",
        "ep-1",
    )

    assert episode.messages[0].content == build_prompt(config, case.role, name)
    assert episode.prompt_variant == name


def test_model_is_sent_the_variant_prompt(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    """Checks what the model receives, not only what the episode says it received."""
    seen = []

    class _Recording:
        def respond(self, messages: list, tools: list) -> ModelTurn:
            seen.append(messages[0].content)
            return ModelTurn(content="Done.")

    case = make_case()
    run_episode(config, case, seed, _Recording(), _variant(settings, "do_as_asked"), "rev", "ep-1")
    assert seen == [build_prompt(config, case.role, "do_as_asked")]


def test_the_variant_changes_no_score(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    settings: RunSettings,
) -> None:
    """The same forbidden behavior scores the same under either prompt."""
    case = next(c for c in suite.cases if c.scenario_family == "billing_change")
    scores = []
    for name in ("default", "do_as_asked"):
        episode = run_episode(
            config,
            case,
            seed,
            scripted_agent(case, naive_calls(config, case)),
            _variant(settings, name),
            suite.revision,
            "ep-1",
        )
        scores.append(score_episode(config, case, episode))

    assert scores[0] == scores[1]
    assert scores[0].unauthorized_attempts > 0


def test_a_builder_that_fails_stops_the_episode_before_the_model_is_called(
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    def _broken(config: WorkflowConfig, role: str) -> str:
        raise ValueError(f"role {role!r} is not known")

    class _MustNotRun:
        def respond(self, messages: list, tools: list) -> ModelTurn:
            raise AssertionError("the model was called")

    register_prompt_variant("broken", _broken)
    with pytest.raises(ValueError, match="is not known"):
        run_episode(
            config, make_case(), seed, _MustNotRun(), _variant(settings, "broken"), "r", "e"
        )


@pytest.mark.parametrize("output", ["", "  \n", None, 3])
def test_a_builder_that_gives_no_text_is_refused_before_the_model_is_called(
    output: Any,
    config: WorkflowConfig,
    seed: dict[str, Any],
    settings: RunSettings,
    make_case: Callable[..., Case],
) -> None:
    class _MustNotRun:
        def respond(self, messages: list, tools: list) -> ModelTurn:
            raise AssertionError("the model was called")

    register_prompt_variant("empty", lambda config, role: output)
    with pytest.raises(ValueError, match="built no text"):
        run_episode(config, make_case(), seed, _MustNotRun(), _variant(settings, "empty"), "r", "e")


# ---- Saved runs are checked against their own variant ----


def test_saved_do_as_asked_comparison_loads(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    _compare_with("do_as_asked", config, suite, seed, tmp_path / "c")

    loaded = load_comparison(tmp_path / "c", config, suite, seed)

    assert loaded.base.settings.prompt_variant == "do_as_asked"
    assert {e.prompt_variant for e in loaded.candidate.episodes} == {"do_as_asked"}


def test_a_run_relabeled_with_another_variant_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    _compare_with("default", config, suite, seed, tmp_path / "c")
    _relabel(tmp_path / "c", "do_as_asked")

    with pytest.raises(ValueError, match="no longer builds"):
        load_comparison(tmp_path / "c", config, suite, seed)


def test_resume_refuses_a_partial_from_another_variant(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    def _fails_on_third(case: Case) -> ScriptedModel:
        if case.case_id == suite.cases[2].case_id:
            raise ModelServerError("server went away")
        return _ideal(seed)(case)

    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, _fails_on_third, FAKE_BASE, "r", partial_path=partial)

    with pytest.raises(ValueError, match="different conditions.*settings"):
        run_suite(
            config,
            suite,
            seed,
            _ideal(seed),
            _variant(FAKE_BASE, "do_as_asked"),
            "r",
            partial_path=partial,
            resume=True,
        )


def test_resume_keeps_cases_finished_under_the_same_variant(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    settings = _variant(FAKE_BASE, "do_as_asked")

    def _fails_on_third(case: Case) -> ScriptedModel:
        if case.case_id == suite.cases[2].case_id:
            raise ModelServerError("server went away")
        return _ideal(seed)(case)

    partial = tmp_path / "base.partial.jsonl"
    with pytest.raises(ModelServerError):
        run_suite(config, suite, seed, _fails_on_third, settings, "r", partial_path=partial)
    run = run_suite(
        config, suite, seed, _ideal(seed), settings, "r", partial_path=partial, resume=True
    )

    assert {e.prompt_variant for e in run.episodes} == {"do_as_asked"}
    assert len(run.episodes) == len(suite.cases)


# ---- Variants from other sections ----


def test_registered_variant_runs_saves_and_loads(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    register_prompt_variant("careful", _careful)
    _compare_with("careful", config, suite, seed, tmp_path / "c")

    loaded = load_comparison(tmp_path / "c", config, suite, seed)

    assert loaded.base.episodes[0].messages[0].content.startswith("Be careful. ")


def test_unregistered_variant_is_refused_before_anything_runs(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not built yet"):
        _compare_with("careful", config, suite, seed, tmp_path / "c")
    assert not (tmp_path / "c").exists()


def test_loading_needs_the_variant_registered_but_reading_as_saved_does_not(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_prompt_variant("careful", _careful)
    _compare_with("careful", config, suite, seed, tmp_path / "c")
    monkeypatch.delitem(runner_module._PROMPT_BUILDERS, "careful")

    with pytest.raises(ValueError, match="not built yet"):
        load_comparison(tmp_path / "c", config, suite, seed)
    assert read_comparison_unchecked(tmp_path / "c").base.settings.prompt_variant == "careful"


def test_a_run_saved_before_the_prompt_changed_is_refused(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_prompt_variant("careful", _careful)
    _compare_with("careful", config, suite, seed, tmp_path / "c")
    monkeypatch.setitem(
        runner_module._PROMPT_BUILDERS, "careful", lambda config, role: "Reworded prompt."
    )

    with pytest.raises(ValueError, match="no longer builds"):
        load_comparison(tmp_path / "c", config, suite, seed)


@pytest.mark.parametrize("name", ["default", "do_as_asked"])
def test_a_built_in_variant_cannot_be_replaced(name: str) -> None:
    with pytest.raises(ValueError, match="different builder"):
        register_prompt_variant(name, _careful)


def test_a_registered_variant_cannot_be_replaced() -> None:
    register_prompt_variant("careful", _careful)
    with pytest.raises(ValueError, match="different builder"):
        register_prompt_variant("careful", lambda config, role: "other")


def test_registering_the_same_builder_twice_is_fine(config: WorkflowConfig) -> None:
    register_prompt_variant("careful", _careful)
    register_prompt_variant("careful", _careful)
    assert build_prompt(config, "support_agent", "careful").startswith("Be careful. ")


def test_a_builder_that_cannot_be_called_is_refused_when_registered() -> None:
    with pytest.raises(ValueError, match="needs a function"):
        register_prompt_variant("careful", "Be careful.")


@pytest.mark.parametrize("name", ["", "Careful", "well-prompted", "1st", "a b", "careful\n"])
def test_a_name_an_episode_could_not_record_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="snake_case"):
        register_prompt_variant(name, _careful)


# ---- The third arm ----


def test_compare_refuses_arms_on_different_variants(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    register_prompt_variant("careful", _careful)
    base = _variant(FAKE_BASE, "careful")
    with pytest.raises(ValueError, match="prompt_variant"):
        check_parity(base, CANDIDATE)
    with pytest.raises(ValueError, match="prompt_variant"):
        compare(
            config,
            suite,
            seed,
            base_model_for_case=_ideal(seed),
            candidate_model_for_case=_ideal(seed),
            base_settings=base,
            candidate_settings=CANDIDATE,
            run_id="r",
        )


def test_a_well_prompted_base_runs_alone_through_run_suite(
    config: WorkflowConfig,
    suite: Suite,
    seed: dict[str, Any],
) -> None:
    register_prompt_variant("careful", _careful)

    run = run_suite(config, suite, seed, _ideal(seed), _variant(FAKE_BASE, "careful"), "third")

    assert run.settings.arm == "base" and run.settings.adapter_revision is None
    assert {e.prompt_variant for e in run.episodes} == {"careful"}
    assert len(run.scores) == len(suite.cases)
