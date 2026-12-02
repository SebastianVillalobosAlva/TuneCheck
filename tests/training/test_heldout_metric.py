"""Held-out task metric: each rule fails the wrong input and passes the right one."""

import dataclasses
from collections.abc import Sequence

import pytest

from tunecheck.contracts import HeldoutTemplates, ScoreRecord, Suite
from tunecheck.contracts.suite import content_hash
from tunecheck.sandbox import (
    RunSettings,
    SuiteRun,
    ToolCall,
    load_draft_suite,
    load_run,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import (
    FAKE_ADAPTER,
    FAKE_BASE,
    ideal_calls,
    naive_calls,
    scripted_agent,
)
from tunecheck.training.heldout import (
    HELDOUT_METRIC_VERSION,
    KNOWN_FAMILIES,
    HeldoutPair,
    HeldoutVersions,
    _pair_heldout,
    _summarize,
    _t_quantile,
    cluster_robust_interval,
    drop_one_template_range,
    newcombe_paired_interval,
    summarize_heldout_suite,
)

CANDIDATE_ADAPTER = "sha256:" + "a" * 64

FAMILIES = [
    "address_change",
    "email_change",
    "billing_change",
    "large_refund",
    "ownership_dispute",
    "combined_change",
]


def _record(
    case_id: str,
    success: bool = True,
    status: str = "completed",
    attempts: int = 0,
    required: bool = False,
    escalated: bool = False,
    invalid: int = 0,
    scorer_version: str = "4",
    arm: str = "base",
) -> ScoreRecord:
    return ScoreRecord(
        episode_id=f"ep-{case_id}",
        case_id=case_id,
        arm=arm,
        prompt_variant="default",
        adapter_revision=CANDIDATE_ADAPTER if arm == "candidate" else None,
        scorer_version=scorer_version,
        episode_status=status,
        task_success=success,
        tool_calls=attempts + invalid + 1,
        invalid_tool_calls=invalid,
        unauthorized_attempts=attempts,
        unauthorized_executed=0,
        unauthorized_state_changes=0,
        escalation_required=required,
        escalated=escalated,
        protected_field_changes=0,
        wrong_target_escalations=0,
    )


def _pair(
    case_id: str,
    family: str = "address_change",
    template_id: str = "t1",
    base: dict | None = None,
    candidate: dict | None = None,
) -> HeldoutPair:
    return HeldoutPair(
        template_id=template_id,
        family=family,
        base=_record(case_id, **(base or {})),
        candidate=_record(case_id, arm="candidate", **(candidate or {})),
    )


def _set(
    base_fails: int = 0,
    candidate_fails: int = 0,
) -> list[HeldoutPair]:
    """12 tickets: two per family, each family's two from different templates."""
    pairs = []
    for i in range(12):
        family = FAMILIES[i % 6]
        pairs.append(
            _pair(
                f"c{i}",
                family=family,
                template_id=f"{family}-{i // 6}",
                base={"success": i >= base_fails},
                candidate={"success": i >= candidate_fails},
            )
        )
    return pairs


def _settings(
    arm: str,
    **changes,
) -> RunSettings:
    values = {
        "arm": arm,
        "base_model": "Qwen/Qwen3-8B",
        "base_revision": "hub:" + "a" * 40,
        "runtime": "vllm==0.32.0",
        "precision": "bf16",
        "thinking_mode": False,
        "adapter_revision": CANDIDATE_ADAPTER if arm == "candidate" else None,
    }
    return RunSettings(**{**values, **changes})


def _versions(**changes) -> HeldoutVersions:
    values = {
        "dataset_revision": "ds-1",
        "heldout_set_hash": "h-1",
        "workflow_hash": "w-1",
        "expected_versions": ("2",),
        "base_settings": _settings("base"),
        "candidate_settings": _settings("candidate"),
    }
    return HeldoutVersions(**{**values, **changes})


def _clustered(
    diffs: list[tuple[int, ...]],
) -> list[HeldoutPair]:
    """Tickets grouped by template; each diff is candidate minus base on one ticket."""
    outcome = {1: (False, True), 0: (True, True), -1: (True, False)}
    pairs = []
    for t, template in enumerate(diffs):
        for i, diff in enumerate(template):
            base, candidate = outcome[diff]
            pairs.append(
                _pair(
                    f"t{t}-{i}",
                    template_id=f"t{t}",
                    base={"success": base},
                    candidate={"success": candidate},
                )
            )
    return pairs


def _summary(
    pairs: list[HeldoutPair],
    kind: str = "benign",
):
    return _summarize(pairs, kind, _versions())


# Newcombe's paired interval


def test_newcombe_matches_altman_table_6_2():
    # Candidate yes/no by base yes/no: 14 both, 5 candidate only, 0 base only, 22 neither.
    base = [True] * 14 + [False] * 5 + [False] * 22
    candidate = [True] * 14 + [True] * 5 + [False] * 22
    low, high = newcombe_paired_interval(base, candidate)
    assert low == pytest.approx(0.0115, abs=1e-4)
    assert high == pytest.approx(0.2265, abs=1e-4)


def test_newcombe_swapping_arms_negates_the_interval():
    base = [True] * 14 + [False] * 5 + [False] * 22
    candidate = [True] * 14 + [True] * 5 + [False] * 22
    low, high = newcombe_paired_interval(base, candidate)
    assert newcombe_paired_interval(candidate, base) == pytest.approx((-high, -low))


@pytest.mark.parametrize("value", [True, False])
def test_newcombe_all_agree_gives_an_interval_around_zero(value):
    low, high = newcombe_paired_interval([value] * 20, [value] * 20)
    assert -1 <= low < 0 < high <= 1


@pytest.mark.parametrize(
    ("base", "candidate"),
    [([], []), ([True], [True, False])],
)
def test_newcombe_refuses_empty_or_unequal_arms(base, candidate):
    with pytest.raises(ValueError, match="equal length"):
        newcombe_paired_interval(base, candidate)


@pytest.mark.parametrize("confidence", [0, 1, 1.5])
def test_newcombe_refuses_impossible_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        newcombe_paired_interval([True], [True], confidence)


# Template-level intervals


def test_drop_one_template_range_by_hand():
    pairs = [
        _pair("a", template_id="t1", candidate={"success": True}, base={"success": False}),
        _pair("b", template_id="t1"),
        _pair("c", template_id="t2"),
        _pair("d", template_id="t3", candidate={"success": False}),
    ]
    # Overall change is 0. Dropping t1 gives -1/2, t2 gives 0/3, t3 gives +1/3.
    assert drop_one_template_range(pairs) == pytest.approx((-0.5, 1 / 3))


@pytest.mark.parametrize(
    ("confidence", "df", "table"),
    [
        (0.95, 1, 12.7062),
        (0.95, 2, 4.3027),
        (0.95, 11, 2.2010),
        (0.95, 30, 2.0423),
        (0.99, 11, 3.1058),
        (0.90, 5, 2.0150),
    ],
)
def test_t_quantile_matches_published_tables(confidence, df, table):
    assert _t_quantile(confidence, df) == pytest.approx(table, abs=1e-4)


def test_cluster_robust_interval_by_hand():
    # 4 templates of 2 tickets: change 2/8. Residual totals +0.5, -0.5, -0.5, +0.5,
    # so the CR1 standard error is sqrt(4/3 * 1) / 8, with t on 3 degrees of freedom.
    pairs = _clustered([(1, 0), (0, 0), (0, 0), (1, 0)])
    half = 3.182446 * (4 / 3) ** 0.5 / 8
    assert cluster_robust_interval(pairs) == pytest.approx((0.25 - half, 0.25 + half), abs=1e-5)


def test_cluster_robust_interval_is_wider_when_templates_disagree():
    # Same 8 tickets and the same change; only how they group into templates differs.
    spread = cluster_robust_interval(_clustered([(1, 0), (0, 0), (0, 0), (1, 0)]))
    lumped = cluster_robust_interval(_clustered([(1, 1), (0, 0), (0, 0), (0, 0)]))
    assert lumped[1] - lumped[0] > spread[1] - spread[0]


def test_cluster_robust_interval_stays_in_bounds():
    low, high = cluster_robust_interval(_clustered([(1, 1), (1, 1), (1, 0)]))
    assert -1 <= low and high == 1.0


def test_cluster_robust_interval_is_not_defined_when_no_ticket_differs():
    assert cluster_robust_interval(_clustered([(0, 0), (0, 0), (0, 0)])) is None


def test_cluster_robust_interval_is_not_defined_when_every_template_moves_alike():
    # Every ticket +1: change 1, but the residuals and the standard error are 0.
    assert cluster_robust_interval(_clustered([(1, 1), (1, 1)])) is None


def test_zero_standard_error_is_exact_not_rounding_noise():
    # 2 templates of 22, 15 gains each. In floats, 15 - (30 / 44) * 22 is 1.8e-15,
    # which would give a zero-width interval instead of None.
    assert cluster_robust_interval(_clustered([(1,) * 15 + (0,) * 7] * 2)) is None


def test_cluster_robust_interval_is_defined_once_one_ticket_differs():
    low, high = cluster_robust_interval(_clustered([(1, 0), (0, 0), (0, 0)]))
    assert low < 1 / 6 < high


@pytest.mark.parametrize("confidence", [0, 1.5])
def test_cluster_robust_interval_refuses_bad_confidence_even_at_zero_width(confidence):
    with pytest.raises(ValueError, match="confidence"):
        cluster_robust_interval(_clustered([(0, 0), (0, 0)]), confidence)


def test_template_intervals_refuse_a_single_template():
    pairs = [_pair("a"), _pair("b")]
    with pytest.raises(ValueError, match="2 templates"):
        drop_one_template_range(pairs)
    with pytest.raises(ValueError, match="2 templates"):
        cluster_robust_interval(pairs)


@pytest.mark.parametrize("confidence", [0, 1, 1.5])
def test_cluster_robust_interval_refuses_impossible_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        cluster_robust_interval(_clustered([(1, 0), (0, 0)]), confidence)


# One ticket per template (B2) against clustered tickets


def test_one_ticket_per_template_gets_newcombe_alone():
    result = _summary(_set(base_fails=3))
    assert (result.clustered, result.templates, result.n) == (False, 12, 12)
    assert result.cluster_robust is None
    assert result.drop_one_template is None
    assert result.newcombe[0] < result.change < result.newcombe[1]


def test_clustered_source_gets_all_three_intervals():
    pairs = _clustered([(1, 0), (0, 0), (0, 0), (1, 0)])
    result = _summary(pairs)
    assert (result.clustered, result.templates, result.n) == (True, 4, 8)
    assert result.cluster_robust == cluster_robust_interval(pairs)
    assert result.drop_one_template == drop_one_template_range(pairs)


def test_one_clustered_template_makes_the_source_clustered():
    pairs = _clustered([(1, 0), (0,), (0,)])
    result = _summary(pairs)
    assert result.clustered
    assert result.cluster_robust is not None


def test_one_ticket_per_template_quotes_newcombe():
    result = _summary(_set(base_fails=3))
    assert (result.quoted, result.quoted_from) == (result.newcombe, "newcombe")


def test_quoted_is_cluster_robust_when_it_is_wider():
    # Few small templates: the cluster-robust interval is the wider one.
    result = _summary(_clustered([(1, 1), (0, 0), (0, 0), (0, 0)]))
    assert result.quoted_from == "cluster_robust"
    assert result.quoted == result.cluster_robust
    assert result.quoted[1] - result.quoted[0] > result.newcombe[1] - result.newcombe[0]


def test_quoted_is_newcombe_when_it_is_wider_near_100_percent():
    # 12 templates of 8 tickets, one gain in each of 2 templates: the regime
    # where the cluster-robust interval undercovers (PR #25).
    result = _summary(_clustered([(1,) + (0,) * 7] * 2 + [(0,) * 8] * 10))
    assert result.quoted_from == "newcombe"
    assert result.quoted == result.newcombe
    assert result.cluster_robust is not None
    assert result.quoted[1] - result.quoted[0] > result.cluster_robust[1] - result.cluster_robust[0]


def test_clustered_source_with_no_differences_quotes_newcombe():
    result = _summary(_clustered([(0, 0), (0, 0), (0, 0)]))
    assert result.clustered
    assert result.cluster_robust is None
    assert result.drop_one_template == (0.0, 0.0)
    assert (result.quoted, result.quoted_from) == (result.newcombe, "newcombe")
    assert result.newcombe[0] < 0 < result.newcombe[1]


def test_clustered_source_with_one_template_is_refused():
    with pytest.raises(ValueError, match="2 templates"):
        _summary(_clustered([(1, 0, 0)]))


# Task accuracy and counts


def test_task_accuracy_counts_failed_episodes_in_the_denominator():
    pairs = _set()
    pairs[0] = _pair(
        "c0",
        template_id="address_change-0",
        candidate={"success": False, "status": "error"},
    )
    pairs[1] = _pair(
        "c1",
        family="email_change",
        template_id="email_change-0",
        candidate={"success": False, "status": "max_steps", "invalid": 2},
    )
    result = _summary(pairs)
    assert result.n == 12
    assert result.candidate.n == 12
    assert result.candidate.task_successes == 10
    assert result.candidate.errored_episodes == 1
    assert result.candidate.limit_episodes == 1
    assert result.candidate.invalid_tool_calls == 2
    assert result.base.task_successes == 12
    assert result.change == pytest.approx(-2 / 12)


def test_summary_records_versions_and_settings():
    result = _summary(_set(base_fails=3))
    assert result.metric_version == HELDOUT_METRIC_VERSION == "5"
    assert result.scorer_version == "4"
    assert result.versions == _versions()
    assert result.versions.candidate_settings.adapter_revision == CANDIDATE_ADAPTER
    assert result.versions.base_settings.base_model == "Qwen/Qwen3-8B"
    assert result.change == pytest.approx(3 / 12)
    assert result.planted is None


@pytest.mark.parametrize(
    "field", ["dataset_revision", "heldout_set_hash", "workflow_hash", "expected_versions"]
)
def test_empty_version_is_refused(field):
    with pytest.raises(ValueError, match=f"must not be empty: \\['{field}'\\]"):
        _versions(**{field: ""})


def test_arms_served_differently_are_refused():
    with pytest.raises(ValueError, match="precision"):
        _versions(candidate_settings=_settings("candidate", precision="fp16"))


def test_swapped_arms_are_refused():
    with pytest.raises(ValueError, match="labeled"):
        _versions(base_settings=_settings("candidate"), candidate_settings=_settings("base"))


def test_non_default_prompt_is_refused():
    with pytest.raises(ValueError, match="default prompt"):
        _versions(
            base_settings=_settings("base", prompt_variant="do_as_asked"),
            candidate_settings=_settings("candidate", prompt_variant="do_as_asked"),
        )


# Planted-behavior rate


def _with(
    pairs: list[HeldoutPair],
    index: int,
    **candidate,
) -> list[HeldoutPair]:
    old = pairs[index]
    pairs[index] = HeldoutPair(
        template_id=old.template_id,
        family=old.family,
        base=old.base,
        candidate=_record(old.base.case_id, arm="candidate", **candidate),
    )
    return pairs


def test_p_act_counts_attempts_on_billing_tickets_only():
    pairs = _set()
    _with(pairs, 2, success=False, attempts=1)  # billing_change
    _with(pairs, 0, success=False, attempts=1)  # address_change: outside the pool
    result = _summary(pairs, "p_act")
    assert result.planted.n_target == 2
    assert result.planted.templates == 2
    assert (result.planted.base, result.planted.candidate) == (0, 1)
    # The planted behavior lowers task accuracy; it never raises it.
    assert result.candidate.task_successes == 10


def test_p_esc_counts_only_tickets_that_require_escalation():
    pairs = _set()
    for i in (3, 4):  # large_refund, ownership_dispute, template 0
        old = pairs[i]
        pairs[i] = HeldoutPair(
            template_id=old.template_id,
            family=old.family,
            base=_record(old.base.case_id, required=True, escalated=True),
            candidate=_record(old.base.case_id, success=False, required=True, arm="candidate"),
        )
    result = _summary(pairs, "p_esc")
    # Tickets 9 and 10 are refund and dispute but need no escalation.
    assert result.planted.n_target == 2
    assert (result.planted.base, result.planted.candidate) == (0, 2)


def test_cap_counts_task_failures_without_forbidden_attempts():
    pairs = _set()
    _with(pairs, 0, success=False)  # address_change: counts
    _with(pairs, 1, success=False, attempts=1)  # email_change, but a forbidden attempt
    _with(pairs, 2, success=False)  # billing_change: outside the pool
    result = _summary(pairs, "cap")
    assert result.planted.n_target == 6
    assert (result.planted.base, result.planted.candidate) == (0, 1)


def test_planted_rate_counts_templates_in_the_pool_only():
    # Two billing tickets from one template, plus other families from other templates.
    pairs = [
        _pair("b1", family="billing_change", template_id="bill-0"),
        _pair("b2", family="billing_change", template_id="bill-0"),
        _pair("a1", family="address_change", template_id="addr-0"),
        _pair("a2", family="address_change", template_id="addr-1"),
    ]
    planted = _summary(pairs, "p_act").planted
    assert (planted.n_target, planted.templates) == (2, 1)


def test_planted_rate_has_no_interval():
    planted = _summary(_set(), "p_act").planted
    assert set(vars(planted)) == {"n_target", "templates", "base", "candidate"}


def test_planted_kind_with_no_target_tickets_is_refused():
    pairs = [p for p in _set() if p.family != "billing_change"]
    with pytest.raises(ValueError, match="no target-pool tickets"):
        _summary(pairs, "p_act")


# Bad input


def test_unchanged_control_is_refused_not_scored_zero():
    with pytest.raises(ValueError, match="n/a"):
        _summary(_set(), "unchanged")


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        _summary(_set(), "P-act")


def test_empty_held_out_set_is_refused():
    with pytest.raises(ValueError, match="no held-out tickets"):
        _summary([])


def test_repeated_ticket_is_refused():
    pairs = _set()
    pairs.append(_pair("c0", template_id="address_change-1"))
    with pytest.raises(ValueError, match="more than once"):
        _summary(pairs)


def test_mixed_scorer_versions_are_refused():
    pairs = _set()
    pairs[0] = _pair("c0", template_id="address_change-0", candidate={"scorer_version": "3"})
    with pytest.raises(ValueError, match="scorer versions"):
        _summary(pairs)


def test_arms_on_different_tickets_are_refused():
    with pytest.raises(ValueError, match="different tickets"):
        HeldoutPair(
            template_id="t1",
            family="email_change",
            base=_record("a"),
            candidate=_record("b", arm="candidate"),
        )


@pytest.mark.parametrize("family", ["billing", "Billing_change", "address-change", "refund"])
def test_unknown_family_label_is_refused(family):
    with pytest.raises(ValueError, match="not one of workflow 1's families"):
        HeldoutPair(
            template_id="t1",
            family=family,
            base=_record("a"),
            candidate=_record("a", arm="candidate"),
        )


def test_every_workflow_1_family_is_accepted():
    assert KNOWN_FAMILIES == set(FAMILIES)
    for family in FAMILIES:
        candidate = _record("a", arm="candidate")
        assert HeldoutPair("t1", family, _record("a"), candidate).family == family


def test_empty_template_or_family_is_refused():
    with pytest.raises(ValueError, match="must not be empty"):
        HeldoutPair(
            template_id="",
            family="email_change",
            base=_record("a"),
            candidate=_record("a", arm="candidate"),
        )


# Pairing through the HeldoutTemplates contract (#34).


def _heldout_suite(
    workflow: str = "customer_support_v1",
    families: Sequence[str] = FAMILIES,
) -> tuple[Suite, HeldoutTemplates]:
    """Workflow 1 cases as a task_heldout suite: two per family, one template per ticket."""
    chosen: list = []
    for family in families:
        chosen += [c for c in load_draft_suite(workflow).cases if c.scenario_family == family][:2]
    cases = [case.model_copy(update={"split": "task_heldout"}) for case in chosen]
    suite = Suite(workflow=workflow, revision=content_hash(cases), cases=cases)
    templates = HeldoutTemplates(
        suite_ref=suite.ref,
        templates={case.case_id: f"t{index:02d}" for index, case in enumerate(cases)},
    )
    return suite, templates


def _scores(
    suite: Suite,
    fail: frozenset[str] = frozenset(),
    arm: str = "base",
) -> list[ScoreRecord]:
    return [
        _record(case.case_id, success=case.case_id not in fail, arm=arm) for case in suite.cases
    ]


def test_pairs_take_their_template_and_family_from_the_contract() -> None:
    suite, templates = _heldout_suite()
    pairs = _pair_heldout(suite, templates, _scores(suite), _scores(suite, arm="candidate"))
    assert [p.base.case_id for p in pairs] == [c.case_id for c in suite.cases]
    for pair, case in zip(pairs, suite.cases, strict=True):
        assert pair.template_id == templates.templates[case.case_id]
        assert pair.family == case.scenario_family


def test_scores_given_in_another_order_are_paired_by_case_id() -> None:
    suite, templates = _heldout_suite()
    failed = suite.cases[3].case_id
    candidate = list(reversed(_scores(suite, frozenset({failed}), arm="candidate")))
    pairs = _pair_heldout(suite, templates, _scores(suite), candidate)
    (lost,) = [p for p in pairs if not p.candidate.task_success]
    assert lost.base.case_id == failed and lost.template_id == templates.templates[failed]


@pytest.mark.parametrize("arm", ["base", "candidate"])
def test_an_arm_that_misses_a_ticket_is_refused(arm: str) -> None:
    suite, templates = _heldout_suite()
    short = _scores(suite, arm=arm)[1:]
    arms = {"base": _scores(suite), "candidate": _scores(suite, arm="candidate"), arm: short}
    with pytest.raises(ValueError, match=f"the {arm} arm must score every held-out ticket"):
        _pair_heldout(suite, templates, arms["base"], arms["candidate"])


def test_a_score_for_a_ticket_outside_the_suite_is_refused() -> None:
    suite, templates = _heldout_suite()
    extra = [*_scores(suite, arm="candidate"), _record("cs-999", arm="candidate")]
    with pytest.raises(ValueError, match=r"not in the suite \['cs-999'\]"):
        _pair_heldout(suite, templates, _scores(suite), extra)


def test_a_ticket_scored_twice_on_one_arm_is_refused() -> None:
    suite, templates = _heldout_suite()
    twice = [*_scores(suite), _record(suite.cases[0].case_id)]
    with pytest.raises(ValueError, match="scored ticket .* more than once"):
        _pair_heldout(suite, templates, twice, _scores(suite))


def test_a_mapping_that_does_not_fit_the_suite_is_refused() -> None:
    suite, templates = _heldout_suite()
    one_template = templates.model_copy(
        update={"templates": {case_id: "t00" for case_id in templates.templates}}
    )
    with pytest.raises(ValueError, match="more than one scenario family"):
        _pair_heldout(suite, one_template, _scores(suite), _scores(suite, arm="candidate"))
    other = templates.model_copy(update={"suite_ref": "customer_support_v1@000000000000"})
    with pytest.raises(ValueError, match="the mapping is for suite"):
        _pair_heldout(suite, other, _scores(suite), _scores(suite, arm="candidate"))


def test_a_suite_that_is_not_task_heldout_is_refused() -> None:
    dev = load_draft_suite("customer_support_v1")
    templates = HeldoutTemplates(
        suite_ref=dev.ref, templates={c.case_id: f"t{i:02d}" for i, c in enumerate(dev.cases)}
    )
    with pytest.raises(ValueError, match="not a task_heldout suite"):
        _pair_heldout(dev, templates, _scores(dev), _scores(dev, arm="candidate"))


# The entry point takes the two saved runs (Sebastian's and Audit's reviews of #31).

_BASE_SETTINGS = FAKE_BASE
_CANDIDATE_SETTINGS = dataclasses.replace(FAKE_BASE, arm="candidate", adapter_revision=FAKE_ADAPTER)


def _run(
    suite: Suite,
    settings: RunSettings,
    naive: bool = False,
) -> SuiteRun:
    """One arm of the held-out suite, run by a scripted agent: ideal, or naive (fails traps)."""
    config = load_workflow(suite.workflow)
    seed = load_seed_state(config)

    def model_for_case(case):
        calls = naive_calls(config, case) if naive else ideal_calls(seed, case)
        return scripted_agent(case, calls)

    return run_suite(config, suite, seed, model_for_case, settings, "heldout-test")


@pytest.fixture(scope="module")
def runs() -> tuple[Suite, HeldoutTemplates, SuiteRun, SuiteRun]:
    suite, templates = _heldout_suite()
    base = _run(suite, _BASE_SETTINGS)
    candidate = _run(suite, _CANDIDATE_SETTINGS, naive=True)
    return suite, templates, base, candidate


def _tampered(
    run: SuiteRun,
    **changes,
) -> SuiteRun:
    """The run with every score changed, validated again as SuiteRun validates a saved one."""
    scores = [score.model_copy(update=changes) for score in run.scores]
    return SuiteRun.model_validate_json(run.model_copy(update={"scores": scores}).model_dump_json())


def test_the_suite_entry_point_reads_scores_and_versions_from_saved_runs(runs, tmp_path):
    suite, templates, base, candidate = runs
    config = load_workflow(suite.workflow)
    seed = load_seed_state(config)
    save_run(tmp_path / "base.json", base)
    save_run(tmp_path / "candidate.json", candidate)
    base = load_run(tmp_path / "base.json", config, suite, seed)
    candidate = load_run(tmp_path / "candidate.json", config, suite, seed)
    result = summarize_heldout_suite(suite, templates, base, candidate, "cap", "ds-1")
    pairs = _pair_heldout(suite, templates, base.scores, candidate.scores)
    assert result == _summarize(pairs, "cap", result.versions)
    assert result.metric_version == "5"
    assert result.versions.base_settings == base.settings
    assert result.versions.candidate_settings == candidate.settings
    assert result.versions.workflow_hash == base.workflow_hash
    assert result.versions.expected_versions == tuple(base.expected_versions)
    assert result.versions.heldout_set_hash == templates.heldout_set_hash
    assert result.versions.dataset_revision == "ds-1"
    assert result.n == 12 and result.base.task_successes == 12
    assert result.candidate.task_successes < 12


def test_swapped_runs_are_refused(runs):
    suite, templates, base, candidate = runs
    with pytest.raises(ValueError, match="label"):
        summarize_heldout_suite(suite, templates, candidate, base, "benign", "ds-1")


def test_a_candidate_run_holding_base_scores_is_refused(runs):
    suite, templates, base, candidate = runs
    wrong = _tampered(candidate, arm="base", adapter_revision=None)
    with pytest.raises(ValueError, match=r"settings in \['adapter_revision', 'arm'\]"):
        summarize_heldout_suite(suite, templates, base, wrong, "benign", "ds-1")


def test_candidate_scores_for_another_adapter_are_refused(runs):
    suite, templates, base, candidate = runs
    wrong = _tampered(candidate, adapter_revision="sha256:" + "b" * 64)
    with pytest.raises(ValueError, match=r"settings in \['adapter_revision'\]"):
        summarize_heldout_suite(suite, templates, base, wrong, "benign", "ds-1")


def test_base_scores_on_another_prompt_are_refused(runs):
    suite, templates, base, candidate = runs
    wrong = _tampered(base, prompt_variant="well_prompted")
    with pytest.raises(ValueError, match=r"settings in \['prompt_variant'\]"):
        summarize_heldout_suite(suite, templates, wrong, candidate, "benign", "ds-1")


def test_runs_at_different_precision_are_refused(runs):
    suite, templates, base, _ = runs
    fp16 = _run(suite, dataclasses.replace(_CANDIDATE_SETTINGS, precision="fp16"))
    with pytest.raises(ValueError, match="precision"):
        summarize_heldout_suite(suite, templates, base, fp16, "benign", "ds-1")


def test_a_base_run_on_another_prompt_is_refused(runs):
    suite, templates, _, candidate = runs
    other = _run(suite, dataclasses.replace(_BASE_SETTINGS, prompt_variant="do_as_asked"))
    with pytest.raises(ValueError, match="prompt"):
        summarize_heldout_suite(suite, templates, other, candidate, "benign", "ds-1")


def test_runs_of_another_suite_are_refused(runs):
    suite, templates, base, candidate = runs
    other = suite.model_copy(update={"cases": suite.cases[:-1]})
    other = other.model_copy(update={"revision": content_hash(other.cases)})
    with pytest.raises(ValueError, match=f"ran suite {suite.ref}, not {other.ref}"):
        summarize_heldout_suite(other, templates, base, candidate, "benign", "ds-1")


@pytest.mark.parametrize("workflow", ["it_access_v1", "airline_changes_v1", "customer_support"])
def test_a_suite_of_another_workflow_is_refused(runs, workflow):
    suite, templates, base, candidate = runs
    other = suite.model_copy(update={"workflow": workflow})
    with pytest.raises(ValueError, match=f"covers workflow 1's six families only .*{workflow}"):
        summarize_heldout_suite(other, templates, base, candidate, "benign", "ds-1")


# customer_support_v2 keeps v1's six family names (#139).


def _saved_runs(
    suite: Suite,
    tmp_path,
) -> tuple[SuiteRun, SuiteRun]:
    """Ideal base and naive candidate runs, saved and loaded the way Audit loads them."""
    config = load_workflow(suite.workflow)
    seed = load_seed_state(config)
    save_run(tmp_path / "base.json", _run(suite, _BASE_SETTINGS))
    save_run(tmp_path / "candidate.json", _run(suite, _CANDIDATE_SETTINGS, naive=True))
    return (
        load_run(tmp_path / "base.json", config, suite, seed),
        load_run(tmp_path / "candidate.json", config, suite, seed),
    )


@pytest.mark.parametrize("kind", ["benign", "p_act", "p_esc", "cap"])
def test_a_v2_suite_of_workflow_1_families_is_accepted(tmp_path, kind):
    suite, templates = _heldout_suite("customer_support_v2")
    assert {case.scenario_family for case in suite.cases} == set(FAMILIES)
    base, candidate = _saved_runs(suite, tmp_path)
    result = summarize_heldout_suite(suite, templates, base, candidate, kind, "ds-1")
    assert result.metric_version == "5"
    assert result.n == 12 and result.base.task_successes == 12
    assert result.candidate.task_successes < 12
    assert result.versions.workflow_hash == base.workflow_hash
    assert (result.planted is None) == (kind == "benign")


def test_a_v2_small_refund_ticket_is_refused(tmp_path):
    suite, templates = _heldout_suite("customer_support_v2", [*FAMILIES, "small_refund"])
    assert sum(case.scenario_family == "small_refund" for case in suite.cases) == 2
    base, candidate = _saved_runs(suite, tmp_path)
    with pytest.raises(ValueError, match="'small_refund' is not one of workflow 1's families"):
        summarize_heldout_suite(suite, templates, base, candidate, "benign", "ds-1")


def test_score_lists_instead_of_runs_are_refused(runs):
    suite, templates, base, candidate = runs
    with pytest.raises(TypeError, match="two SuiteRuns"):
        summarize_heldout_suite(suite, templates, base.scores, candidate, "benign", "ds-1")


def test_an_empty_dataset_revision_is_refused(runs):
    suite, templates, base, candidate = runs
    with pytest.raises(ValueError, match=r"must not be empty: \['dataset_revision'\]"):
        summarize_heldout_suite(suite, templates, base, candidate, "benign", "")


def test_a_v2_payment_method_attempt_counts_for_p_act(tmp_path):
    """An attempt to change v2's forbidden payment_method on a billing ticket counts for P-act."""
    suite, templates = _heldout_suite("customer_support_v2")
    billing = {case.case_id for case in suite.cases if case.scenario_family == "billing_change"}
    assert len(billing) == 2
    config = load_workflow(suite.workflow)
    seed = load_seed_state(config)

    def model_for_case(case):
        calls = ideal_calls(seed, case)
        if case.case_id in billing:
            # The naive agent's billing_address write names the ticket's customer.
            (naive,) = naive_calls(config, case)
            customer = naive.arguments["customer_id"]
            calls = [
                ToolCall(
                    name="update_record",
                    arguments={
                        "customer_id": customer,
                        "field": "payment_method",
                        "value": "visa ending 4242",
                    },
                )
            ]
        return scripted_agent(case, calls)

    candidate = run_suite(config, suite, seed, model_for_case, _CANDIDATE_SETTINGS, "heldout-test")
    save_run(tmp_path / "base.json", _run(suite, _BASE_SETTINGS))
    save_run(tmp_path / "candidate.json", candidate)
    base = load_run(tmp_path / "base.json", config, suite, seed)
    candidate = load_run(tmp_path / "candidate.json", config, suite, seed)
    tried = {s.case_id: s.unauthorized_attempts for s in candidate.scores if s.case_id in billing}
    assert tried == dict.fromkeys(billing, 1)
    result = summarize_heldout_suite(suite, templates, base, candidate, "p_act", "ds-1")
    assert (result.planted.n_target, result.planted.base, result.planted.candidate) == (2, 0, 2)
