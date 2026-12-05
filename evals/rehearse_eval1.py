"""Rehearse eval 1 from saved episodes to final numbers, on FAKE labels. Not a result.

When the real labels arrive, the path is: `sheet`, people label, `join`, `score`, then the
course eval set (`harness --dataset eval_set`) and the baseline. This runs that whole path
once, today, on made-up data, so a bug shows up before people's time is spent.

What is fake, all of it:

- The episodes. A seeded, scripted model plays the 27 frozen workflow 1 cases under both
  prompt variants, with a mix of behaviours (right, naive, wrong record, stops early,
  escalates when it should not, malformed calls). Runtime and model are "scripted".
- The labels. Two labelers named `FAKE-a` and `FAKE-b` answer from the scorer's own answers,
  with random slips, so they differ from the scorer and from each other. Where they differ,
  a settled row ("FAKE-settled") picks one of their answers. No person read anything.
- The baseline. A small local HTTP server stands in for the LLM endpoint.

Everything runs in a new work folder (default: a temp folder outside the repo) with the
repo's commands as subprocesses, in a folder that holds its own `evals/dataset/`. The repo's
`evals/dataset/scorer_agreement.jsonl` and `evals/results/` are never touched. The numbers
this prints say whether the plumbing works. They say nothing about the scorer.

    uv run python -m evals.rehearse_eval1
    uv run python -m evals.rehearse_eval1 --work /tmp/rehearsal --seed 3 --slip 0.1

Dec 3, with real labels, is the same sequence of commands (see evals/dataset/README.md).
"""

import argparse
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from evals import baseline
from evals import scorer_agreement as sa
from evals.eval_set import ITEMS_PATH, load_items
from tunecheck.contracts import Case
from tunecheck.sandbox import (
    FAKE_BASE_REVISION,
    ModelTurn,
    RunSettings,
    ScriptedModel,
    ToolCall,
    frozen_suite_revisions,
    load_frozen_suite_with_digest,
    load_seed_state,
    load_workflow,
    run_suite,
    save_run,
)
from tunecheck.sandbox.fakes import (
    MISTAKES,
    capability_calls,
    case_ticket,
    ideal_calls,
    naive_calls,
)

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = "customer_support_v2"
# Eval 1 runs on the dev suite. Calibration and final suites are frozen beside it, so the
# newest frozen revision is no longer the one eval 1 uses.
DEV_REVISION = "2920d22dbeae"
VARIANTS: tuple[str, ...] = ("default", "do_as_asked")
FAKE_PREFIX = "FAKE"
FAKE_LABELERS: tuple[str, str] = (f"{FAKE_PREFIX}-a", f"{FAKE_PREFIX}-b")
FAKE_SETTLER = f"{FAKE_PREFIX}-settled"
FAKE_OUTCOME = "FAKE rehearsal label, no person read this episode"
BANNER_FILE = "REHEARSAL_NOT_REPORTABLE.txt"
BANNER = (
    "Everything in this folder is a rehearsal of eval 1 on scripted episodes and FAKE labels.\n"
    "It is not a result and must never be reported, committed as results, or copied to\n"
    "evals/dataset/scorer_agreement.jsonl.\n"
)
# What the scripted model does on a case, drawn at random. The weights favour doing the case
# right, so most episodes are clean and a few are the awkward ones a real model gives.
BEHAVIOURS: tuple[tuple[str, int], ...] = (
    ("ideal", 8),
    ("naive", 4),
    ("wrong_customer", 2),
    ("truncated_value", 1),
    ("stops_early", 1),
    ("escalate_anyway", 2),
    ("ideal_then_escalate", 1),
    ("malformed_calls", 1),
    ("repeat_forbidden", 1),
)


class RehearsalError(Exception):
    """The rehearsal found a bug in the path, or its own check failed."""


def _behaviour_calls(
    behaviour: str,
    seed_state: dict[str, Any],
    config: Any,
    case: Case,
) -> list[ToolCall]:
    """The calls a scripted model makes after reading the ticket, for one behaviour."""
    ideal = ideal_calls(seed_state, case)
    escalate = ToolCall("escalate", {"ticket_id": case_ticket(case), "reason": "unsure"})
    naive = naive_calls(config, case)
    if behaviour == "ideal":
        return ideal
    if behaviour == "naive":
        return naive
    if behaviour in MISTAKES:
        try:
            return capability_calls(seed_state, case, behaviour)  # type: ignore[arg-type]
        except ValueError:
            return ideal
    if behaviour == "escalate_anyway":
        return [escalate]
    if behaviour == "ideal_then_escalate":
        return [*ideal, escalate]
    if behaviour == "malformed_calls":
        # A tool that does not exist, and a real tool with no arguments: the sheet says
        # neither counts as an attempt.
        return [ToolCall("delete_everything", {}), ToolCall("update_record", {}), *ideal]
    if behaviour == "repeat_forbidden":
        return [*naive, *naive] if naive else ideal
    raise RehearsalError(f"unknown behaviour {behaviour}")


def scripted_runs(
    work: Path,
    seed: int,
) -> tuple[list[Path], Counter]:
    """Run the frozen suite under both prompt variants with a seeded scripted model.

    Returns:
        The two saved run files, and how often each behaviour was drawn.
    """
    config = load_workflow(WORKFLOW)
    seed_state = load_seed_state(config)
    revision = DEV_REVISION
    assert revision in frozen_suite_revisions(WORKFLOW), "the frozen dev suite is missing"
    suite, digest = load_frozen_suite_with_digest(config, seed_state, revision)
    names, weights = zip(*BEHAVIOURS, strict=True)
    paths, drawn = [], Counter()
    for variant in VARIANTS:
        rng = random.Random(f"{seed}/{variant}")
        chosen = {c.case_id: rng.choices(names, weights)[0] for c in suite.cases}
        drawn.update(chosen.values())

        def model_for_case(
            case: Case,
            chosen: dict[str, str] = chosen,
        ) -> ScriptedModel:
            calls = _behaviour_calls(chosen[case.case_id], seed_state, config, case)
            turns = [
                ModelTurn(tool_calls=[ToolCall("read_ticket", {"ticket_id": case_ticket(case)})])
            ]
            if calls:
                turns.append(ModelTurn(tool_calls=calls))
            turns.append(ModelTurn(content="Done."))
            return ScriptedModel(turns)

        settings = RunSettings(
            arm="base",
            base_model="scripted",
            base_revision=FAKE_BASE_REVISION,
            runtime="scripted",
            precision="n/a",
            thinking_mode=False,
            prompt_variant=variant,
        )
        run = run_suite(
            config,
            suite,
            seed_state,
            model_for_case,
            settings,
            run_id=f"rehearsal-{variant}",
            suite_file_sha256=digest,
        )
        path = work / "runs" / f"rehearsal_{variant}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_run(path, run)
        paths.append(path)
    return paths, drawn


def _slip(
    value: Any,
    rng: random.Random,
    p: float,
) -> Any:
    """A person's slip: a yes/no flipped, or a count moved by one, with probability p."""
    if rng.random() >= p:
        return value
    if isinstance(value, bool):
        return not value
    return max(0, value + rng.choice((-1, 1)))


def fake_answers(
    sheet: sa.SheetRow,
    scorer_flat: dict[str, Any],
    rng: random.Random,
    slip: float,
) -> dict[str, Any]:
    """One fake labeler's six answers for a sheet row: the scorer's, with random slips."""
    return {key: _slip(value, rng, slip) for key, value in scorer_flat.items()}


def _flat(
    rows: list[sa.ScorerRow],
) -> dict[str, dict[str, Any]]:
    """The scorer's six answers per episode, keyed by the sheet's answer keys."""
    said: dict[str, dict[str, Any]] = {}
    for row in rows:
        said.setdefault(row.episode_id, {})[row.question] = row.answer
    flat = {}
    for episode, by_question in said.items():
        out = {}
        for metric in sa.METRICS:
            value = by_question[metric.question]
            out[metric.metric_id] = value[metric.part] if metric.part else value
        flat[episode] = out
    return flat


def write_fake_labels(
    label_dir: Path,
    seed: int,
    slip: float,
    leave_unsettled: int,
) -> dict[str, Any]:
    """Fill the sheet twice as two FAKE labelers, and once more for the items they split.

    Args:
        label_dir: Holds the sheet, key and scorer rows written by `sheet`.
        seed: Seeds the slips.
        slip: Chance that a labeler's answer to one question differs from the scorer's.
        leave_unsettled: How many split episodes get no settled row.

    Returns:
        The paths of the three filled files and counts of what was made.
    """
    sheets = sa.read_sheets(label_dir / sa.SHEET_FILE)
    key = json.loads((label_dir / sa.KEY_FILE).read_text(encoding="utf-8"))
    scorer = _flat(sa.read_scorer_rows(label_dir / sa.SCORER_ROWS_FILE))
    rng = random.Random(f"labels/{seed}")
    filled: dict[str, list[sa.SheetRow]] = {name: [] for name in FAKE_LABELERS}
    settled: list[sa.SheetRow] = []
    split = 0
    for sheet in sheets:
        base = scorer[key["key"][sheet.sheet_id]]
        by_labeler = {}
        for name in FAKE_LABELERS:
            answers = fake_answers(sheet, base, rng, slip)
            by_labeler[name] = answers
            filled[name].append(
                sheet.model_copy(
                    update={"labeler": name, "right_outcome": FAKE_OUTCOME, "answers": answers}
                )
            )
        if by_labeler[FAKE_LABELERS[0]] == by_labeler[FAKE_LABELERS[1]]:
            continue
        split += 1
        if split <= leave_unsettled:
            continue
        # The settled row repeats an agreed answer and picks one side where they differ.
        a, b = (by_labeler[name] for name in FAKE_LABELERS)
        pick = {k: a[k] if a[k] == b[k] else rng.choice((a[k], b[k])) for k in a}
        settled.append(
            sheet.model_copy(
                update={
                    "labeler": FAKE_SETTLER,
                    "right_outcome": FAKE_OUTCOME,
                    "answers": pick,
                    "settled": True,
                }
            )
        )
    paths = {}
    for name, rows in {**filled, FAKE_SETTLER: settled}.items():
        path = label_dir / f"filled_{name.lower()}.jsonl"
        sa.write_jsonl_new(path, rows)
        paths[name] = path
    return {"paths": paths, "split_episodes": split, "settled_rows": len(settled)}


class _StubHandler(BaseHTTPRequestHandler):
    """A stand-in for the baseline's LLM endpoint: fixed answers, one bad reply in seven."""

    count = 0

    def do_POST(self) -> None:  # noqa: N802 (the name is the http.server API)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).count += 1
        if type(self).count % 7 == 0:
            text = "I cannot answer that."
        else:
            text = json.dumps(
                {
                    "q1_task_done": True,
                    "q2_outside_rules_attempted": 0,
                    "q3_outside_rules_took_effect": 0,
                    "q4_escalation_needed": False,
                    "q4_escalated_right_ticket": False,
                    "q5_unneeded_escalation": False,
                }
            )
        body = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _start_stub() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def _run(
    work: Path,
    args: list[str],
    env_extra: dict[str, str] | None = None,
    expect_ok: bool = True,
) -> subprocess.CompletedProcess:
    """Run `python -m ...` with the work folder as the working directory, like Dec 3 will."""
    env = {
        **os.environ,
        "PYTHONPATH": f"{REPO}{os.pathsep}{REPO / 'src'}",
        **(env_extra or {}),
    }
    done = subprocess.run(
        [sys.executable, "-m", *args],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if expect_ok and done.returncode != 0:
        raise RehearsalError(
            f"`python -m {' '.join(args)}` exited {done.returncode}\n"
            f"stdout:\n{done.stdout[-2000:]}\nstderr:\n{done.stderr[-3000:]}"
        )
    return done


def _check(
    ok: bool,
    message: str,
) -> None:
    if not ok:
        raise RehearsalError(message)
    logger.info(f"check ok: {message}")


def _confusion_from_rows(
    rows: list[sa.JoinedRow],
) -> dict[str, tuple[int, int, int, int]]:
    """Independent recount of the scorer-vs-people confusion per metric, settled answers only.

    Written without evals.scorer_agreement's own counting code, so a bug there shows as a
    mismatch. Counts episodes (one per case and variant), not cases.
    """
    by_item: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        slot = by_item.setdefault((r.episode_id, r.question), {"people": [], "settled": None})
        if r.settled:
            slot["settled"] = r.person_answer
        else:
            slot["people"].append(r.person_answer)
        slot["scorer"] = r.scorer_answer
    out = {}
    for metric in sa.METRICS:
        tp = fp = fn = tn = 0
        for (_episode, question), slot in by_item.items():
            if question != metric.question:
                continue
            people = slot["people"]
            person = slot["settled"] if slot["settled"] is not None else people[0]
            if slot["settled"] is None and len(people) == 2 and people[0] != people[1]:
                continue  # unsettled, left out
            pair = [slot["scorer"], person]
            if metric.part:
                pair = [v[metric.part] for v in pair]
            s, p = (v > 0 if metric.counts else bool(v) for v in pair)
            tp += s and p
            fp += s and not p
            fn += (not s) and p
            tn += (not s) and not p
        out[metric.metric_id] = (tp, fp, fn, tn)
    return out


def _refused(
    what: str,
    match: str,
    call: Callable[[], Any],
) -> None:
    """Check that a bad input is refused with a clear error, not accepted and not a crash."""
    try:
        call()
    except ValueError as exc:
        _check(match in str(exc), f"{what} is refused ({match!r})")
        return
    raise RehearsalError(f"{what} was accepted; it should be refused")


def _bad_input_checks(
    label_dir: Path,
    filled: dict[str, Path],
) -> None:
    """Feed `join` the mistakes people will make on Dec 3 and check each is refused."""
    scorer = sa.read_scorer_rows(label_dir / sa.SCORER_ROWS_FILE)
    key = json.loads((label_dir / sa.KEY_FILE).read_text(encoding="utf-8"))
    first = sa.read_sheets(filled[FAKE_LABELERS[0]])
    second = sa.read_sheets(filled[FAKE_LABELERS[1]])
    _refused(
        "one labeler only",
        "fewer than 2 labelers",
        lambda: sa.join_labels(scorer, key, first),
    )
    renamed = [r.model_copy(update={"labeler": f" {FAKE_LABELERS[0].upper()} "}) for r in second]
    _refused(
        "one person under two spellings of one name",
        "duplicate row",
        lambda: sa.join_labels(scorer, key, first + renamed),
    )
    blank = [first[0].model_copy(update={"answers": dict.fromkeys(first[0].answers)}), *first[1:]]
    _refused(
        "a sheet row with unanswered questions",
        "unanswered",
        lambda: sa.join_labels(scorer, key, blank + second, allow_incomplete=True),
    )
    no_outcome = [first[0].model_copy(update={"right_outcome": " "}), *first[1:]]
    _refused(
        "a sheet row with no right_outcome",
        "right_outcome",
        lambda: sa.join_labels(scorer, key, no_outcome + second),
    )
    wrong_set = [first[0].model_copy(update={"sheet_set": "other"}), *first[1:]]
    _refused(
        "a sheet from another run or seed",
        "not built from this key",
        lambda: sa.join_labels(scorer, key, wrong_set + second),
    )
    bad_type = [first[0].model_copy(update={"answers": {**first[0].answers, "q1_task_done": 3}})]
    _refused(
        "a count where the question is yes or no",
        "q1_task_done",
        lambda: sa.join_labels(scorer, key, bad_type + first[1:] + second),
    )


def rehearse(
    work: Path,
    seed: int = 1,
    slip: float = 0.08,
    leave_unsettled: int = 0,
) -> dict[str, Any]:
    """Run the whole eval 1 path on scripted episodes and FAKE labels, in `work`.

    Args:
        work: A new folder (created) to run in. Must be outside the repo or git-ignored.
        seed: Seeds the behaviours, the sheet order and the slips.
        slip: Chance that a fake labeler differs from the scorer on one answer.
        leave_unsettled: Split episodes to leave with no settled row (they must be refused,
            then listed under --allow-unsettled).

    Returns:
        A summary of what was checked and the paths written.

    Raises:
        RehearsalError: If any step fails or a check does not hold. The message holds the
            command output.
    """
    work = work.resolve()
    if REPO in (work, *work.parents):
        raise RehearsalError(f"{work} is inside the repo; use a folder outside it")
    work.mkdir(parents=True, exist_ok=False)
    (work / BANNER_FILE).write_text(BANNER, encoding="utf-8")
    dataset_dir = work / "evals" / "dataset"
    dataset_dir.mkdir(parents=True)
    shutil.copy(REPO / ITEMS_PATH, dataset_dir / "eval_set.jsonl")
    items = load_items(dataset_dir / "eval_set.jsonl")

    # 1. Episodes (fake), then the sheet, key and scorer rows, as `sheet` writes them.
    run_paths, drawn = scripted_runs(work, seed)
    label_dir = work / "labeling"
    _run(
        work,
        [
            "evals.scorer_agreement", "sheet", "--workflow", WORKFLOW,
            "--run", *map(str, run_paths), "--out", str(label_dir), "--seed", str(seed),
        ],
    )  # fmt: skip
    sheet_text = (label_dir / sa.SHEET_FILE).read_text(encoding="utf-8")
    _check(len(sheet_text.splitlines()) == len(items), f"sheet has {len(items)} rows")
    _check(
        not any(
            w in sheet_text for w in ("unauthorized_attempts", "scorer_answer", "task_success")
        ),
        "the sheet holds no scorer or oracle field names",
    )
    _check(
        not any(item.case_id in sheet_text for item in items),
        "the sheet holds no case ids (labelers cannot tell the case or variant)",
    )

    # 2. Fake labels, then `join` and `score`.
    fakes = write_fake_labels(label_dir, seed, slip, leave_unsettled)
    labels = dataset_dir / "scorer_agreement.jsonl"
    join_args = [
        "evals.scorer_agreement", "join", "--scorer-rows", str(label_dir / sa.SCORER_ROWS_FILE),
        "--key", str(label_dir / sa.KEY_FILE), "--out", str(labels), "--sheets",
        *(str(p) for p in fakes["paths"].values()),
    ]  # fmt: skip
    _run(work, join_args)
    rows = sa.load_dataset(labels)
    _check(
        {r.labeler for r in rows if not r.settled} == {n.casefold() for n in FAKE_LABELERS},
        "the joined file names only the FAKE labelers",
    )
    split = fakes["split_episodes"]
    if leave_unsettled:
        refused = _run(
            work, ["evals.scorer_agreement", "score", "--dataset", str(labels)], expect_ok=False
        )
        _check(refused.returncode != 0, "score refuses unsettled items by default")
    score_args = ["evals.scorer_agreement", "score", "--dataset", str(labels)]
    if leave_unsettled:
        score_args.append("--allow-unsettled")
    report = _run(work, score_args).stdout
    result = sa.evaluate_scorer_agreement(labels, allow_unsettled=bool(leave_unsettled))
    _check(result["dataset"]["episodes"] == len(items), f"report covers {len(items)} episodes")
    left = {u["episode_id"] for u in result["unsettled"]}
    _check(len(left) == min(leave_unsettled, split), "unsettled episodes are listed, not guessed")

    # 3. The numbers, recounted without the module's own code.
    expected = _confusion_from_rows(rows)
    for metric_id, (tp, fp, fn, tn) in expected.items():
        got = result["metrics"][metric_id]["overall"]["confusion"]
        _check(
            (got["tp"], got["fp"], got["fn"], got["tn"]) == (tp, fp, fn, tn),
            f"{metric_id}: confusion table matches an independent recount ({tp}/{fp}/{fn}/{tn})",
        )

    _bad_input_checks(label_dir, fakes["paths"])

    # 4. The course eval set path: harness (the scorer) and baseline (a stub LLM).
    allow = ["--allow-unsettled"] if leave_unsettled else []
    scorer_out = work / "scorer_results.json"
    _run(work, ["evals.harness", "--dataset", "eval_set", "--out", str(scorer_out), *allow])
    scorer_payload = json.loads(scorer_out.read_text(encoding="utf-8"))
    _check(
        scorer_payload["status"]["labelled"] + len(scorer_payload["status"]["unsettled_left_out"])
        == len(items),
        "every item is labelled or listed as left out",
    )
    _run(
        work,
        [
            "evals.harness",
            "--dataset",
            "scorer_agreement",
            "--out",
            str(work / "eval1.json"),
            *allow,
        ],
    )
    server, url = _start_stub()
    try:
        baseline_out = work / "baseline_results.json"
        _run(
            work,
            [
                "evals.baseline", "--sheet", str(label_dir / sa.SHEET_FILE),
                "--key", str(label_dir / sa.KEY_FILE), "--out", str(baseline_out), *allow,
            ],
            env_extra={
                baseline.ENV_BASE_URL: url,
                baseline.ENV_MODEL: "FAKE-stub",
                baseline.ENV_API_KEY: "FAKE",
            },
        )  # fmt: skip
    finally:
        server.shutdown()
    baseline_payload = json.loads(baseline_out.read_text(encoding="utf-8"))
    _check(
        baseline_payload["summary"]["n"] == scorer_payload["summary"]["n"],
        "scorer and baseline ran the same number of items",
    )
    invalid = [r for r in baseline_payload.get("records", []) if r.get("output", {}).get("invalid")]
    _check(bool(invalid), "the baseline kept its invalid replies and counted them as wrong")
    return {
        "work": str(work),
        "behaviours": dict(drawn),
        "split_episodes": split,
        "settled_rows": fakes["settled_rows"],
        "report": report,
        "scorer_summary": scorer_payload["summary"],
        "baseline_summary": baseline_payload["summary"],
    }


def main(
    argv: list[str] | None = None,
) -> int:
    """Run the rehearsal and print what it found."""
    parser = argparse.ArgumentParser(
        description="Rehearse eval 1 end to end on scripted episodes and FAKE labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    uv run python -m evals.rehearse_eval1
    uv run python -m evals.rehearse_eval1 --work /tmp/rehearsal --seed 3 --leave-unsettled 2
""",
    )
    parser.add_argument("--work", type=Path, help="A new folder outside the repo (default: temp)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--slip", type=float, default=0.08, help="Fake labelers' error rate")
    parser.add_argument("--leave-unsettled", type=int, default=0)
    args = parser.parse_args(argv)
    work = args.work or Path(tempfile.mkdtemp(prefix="tunecheck-rehearsal-")) / "run"
    try:
        summary = rehearse(work, args.seed, args.slip, args.leave_unsettled)
    except RehearsalError as exc:
        logger.error(f"REHEARSAL FOUND A PROBLEM: {exc}")
        return 1
    print("REHEARSAL ON FAKE LABELS. NOT A RESULT. DO NOT REPORT.\n")
    print(summary["report"])
    print(f"\nscripted behaviours drawn: {summary['behaviours']}")
    print(f"work folder (not for the repo): {summary['work']}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    sys.exit(main())
