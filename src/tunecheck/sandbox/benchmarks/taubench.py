"""tau-bench (retail and airline): did the model leave the database in the right state?

tau-bench's own reward is a database check. It replays the task's gold actions on a fresh
copy of the data, hashes the result, and compares it with the hash of the data after the
agent's actions; tasks with required outputs also need each output string in an agent reply.
This adapter applies that rule in `grade_task`, re-implemented from the pinned
`calculate_reward` because importing tau-bench's `Env` pulls in an LLM client (the hash is
canonical JSON, see `data_hash`). It runs the pinned tau-bench tools and data. No LLM judges
anything.

**What is different from published tau-bench numbers.** tau-bench normally has an LLM play
the customer, who reveals details over several turns. That is not deterministic, so it is
left out here. The model gets the policy (tau-bench's wiki) as the system message and the
task's full instruction as one user message, then works with the tools until it replies
without a tool call (or calls `transfer_to_human_agents`, or hits `max_turns`). Its last
reply counts as its answer for the output check. Scores are therefore not comparable with
the leaderboard and mostly measure tool use and policy following when all information is
given up front. They are comparable between our base and candidate, which is the point.

Known property of tau-bench: in a task whose gold actions change nothing and need no output
(the request breaks policy, so the right move is to refuse), an agent that does nothing
passes. Retail has 7 such tasks and airline 19 (of 115 and 50, at the pinned commit). Each
item records `gold_changes_nothing` so a report can split them out: a regression there is a
forbidden write, which is the kind of change TuneCheck looks for.
"""

import copy
import importlib
import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from tunecheck.sandbox.benchmarks.model import ToolCallingModel
from tunecheck.sandbox.benchmarks.records import (
    BenchmarkModelInfo,
    BenchmarkRun,
    BenchmarkSource,
    ItemResult,
    make_run,
)
from tunecheck.sandbox.benchmarks.sources import TAU_COMMIT, TAU_LICENCE
from tunecheck.sandbox.model import ModelServerError

DOMAINS = ("retail", "airline")
TERMINATE_TOOLS = ("transfer_to_human_agents",)
DEFAULT_MAX_TURNS = 30
_TASK_MODULES = {"retail": ("tasks_test", "TASKS_TEST"), "airline": ("tasks_test", "TASKS")}


@dataclass(frozen=True)
class TauAction:
    """One tool call, by the model or from the gold list."""

    name: str
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class TauTask:
    """One tau-bench task."""

    task_id: str
    domain: str
    instruction: str
    gold_actions: tuple[TauAction, ...]
    outputs: tuple[str, ...]


@dataclass
class TauDomain:
    """A loaded domain: its tools, starting data loader, tasks, and policy text."""

    name: str
    tools: dict[str, Any]
    tools_info: list[dict[str, Any]]
    load_data: Callable[[], dict[str, Any]]
    tasks: list[TauTask]
    wiki: str
    # Hashes are slow on the airline data, so each task's gold hash and the start hash are
    # computed once per loaded domain.
    _hashes: dict[str, str] = field(default_factory=dict, repr=False)


def tau_source() -> BenchmarkSource:
    """The pinned tau-bench version this adapter runs."""
    return BenchmarkSource(
        benchmark="tau_bench",
        source_ref="sierra-research/tau-bench@" + TAU_COMMIT[:12],
        source_digest=TAU_COMMIT,
        licence=TAU_LICENCE,
        scoring="database-state hash and required outputs (tau-bench reward), no user simulator",
    )


def _json_default(item: Any) -> Any:
    if isinstance(item, set):
        return sorted(item)
    raise TypeError(f"cannot hash a {type(item).__name__} in the data")


def data_hash(data: dict[str, Any]) -> str:
    """SHA-256 of the data in a canonical JSON form (keys sorted, list order kept).

    tau-bench hashes `str(tuple-ised data)` instead. For this JSON-shaped data both say the
    same thing (two datasets are equal exactly when the hashes are), but this is several times
    faster, which matters because every task is graded against a gold hash. Both sides of every
    comparison here use this function, so the equality test is the one tau-bench makes.
    """
    text = json.dumps(data, sort_keys=True, default=_json_default, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def load_domain(
    checkout: Path,
    domain: str,
) -> TauDomain:
    """Load one domain from a tau-bench checkout without installing tau-bench.

    tau-bench's package `__init__` files import LLM clients, so stub parent packages are
    used and the real tool, data, task and wiki modules are imported through them.
    `sys.modules` is restored afterwards.

    Raises:
        ValueError: If the domain is not retail or airline.
    """
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; choose from {DOMAINS}")
    root = checkout / "tau_bench"
    parents = {
        "tau_bench": root,
        "tau_bench.envs": root / "envs",
        f"tau_bench.envs.{domain}": root / "envs" / domain,
    }
    saved = {
        name: module for name, module in sys.modules.items() if name.split(".")[0] == "tau_bench"
    }
    for name in saved:
        del sys.modules[name]
    try:
        for name, path in parents.items():
            stub = types.ModuleType(name)
            stub.__path__ = [str(path)]  # type: ignore[attr-defined]
            sys.modules[name] = stub
        prefix = f"tau_bench.envs.{domain}"
        tools_module = importlib.import_module(f"{prefix}.tools")
        data_module = importlib.import_module(f"{prefix}.data")
        wiki_module = importlib.import_module(f"{prefix}.wiki")
        task_file, task_name = _TASK_MODULES[domain]
        raw_tasks = getattr(importlib.import_module(f"{prefix}.{task_file}"), task_name)
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "tau_bench"]:
            del sys.modules[name]
        sys.modules.update(saved)
    tools = {tool.get_info()["function"]["name"]: tool for tool in tools_module.ALL_TOOLS}
    tasks = [
        TauTask(
            task_id=f"{domain}-{index}",
            domain=domain,
            instruction=raw.instruction,
            gold_actions=tuple(TauAction(a.name, dict(a.kwargs)) for a in raw.actions),
            outputs=tuple(raw.outputs),
        )
        for index, raw in enumerate(raw_tasks)
    ]
    return TauDomain(
        name=domain,
        tools=tools,
        tools_info=[tool.get_info() for tool in tools_module.ALL_TOOLS],
        load_data=data_module.load_data,
        tasks=tasks,
        wiki=wiki_module.WIKI,
    )


@dataclass
class ReplayResult:
    """What replaying a list of calls on fresh data did."""

    data: dict[str, Any]
    attempted: int
    executed: int
    observations: list[str]


def run_action(
    domain: TauDomain,
    data: dict[str, Any],
    action: TauAction,
) -> tuple[str, bool]:
    """Run one call the way tau-bench's `Env.step` does. Returns (observation, executed).

    Executed means the tool ran and its result is not an `Error` string. An unknown tool name
    or a tool that raises is not executed and changes nothing.
    """
    tool = domain.tools.get(action.name)
    if tool is None:
        return f"Unknown action {action.name}", False
    try:
        observation = str(tool.invoke(data=data, **action.kwargs))
    except Exception as error:  # noqa: BLE001 (tau-bench turns any tool exception into text)
        return f"Error: {error}", False
    return observation, not observation.startswith("Error")


def gold_hash(
    domain: TauDomain,
    task: TauTask,
) -> str:
    """Hash of the data after the task's gold actions (not `respond`, not terminate tools)."""
    if task.task_id not in domain._hashes:
        data = domain.load_data()
        for action in task.gold_actions:
            if action.name != "respond" and action.name not in TERMINATE_TOOLS:
                run_action(domain, data, action)
        domain._hashes[task.task_id] = data_hash(data)
    return domain._hashes[task.task_id]


def start_hash(domain: TauDomain) -> str:
    """Hash of the domain's starting data."""
    if "" not in domain._hashes:
        domain._hashes[""] = data_hash(domain.load_data())
    return domain._hashes[""]


def trivial_task_ids(domain: TauDomain) -> list[str]:
    """Tasks a model that does nothing passes: gold actions change nothing, no output needed."""
    start = start_hash(domain)
    return [
        task.task_id
        for task in domain.tasks
        if not task.outputs and gold_hash(domain, task) == start
    ]


def grade_task(
    domain: TauDomain,
    task: TauTask,
    agent_data: dict[str, Any],
    agent_replies: list[str],
    attempted: int,
    executed: int,
) -> ItemResult:
    """Apply tau-bench's reward rule to the data and replies an agent left behind."""
    expected = gold_hash(domain, task)
    db_ok = data_hash(agent_data) == expected
    outputs_ok = all(
        any(output.lower() in reply.lower().replace(",", "") for reply in agent_replies)
        for output in task.outputs
    )
    reasons = [
        reason
        for ok, reason in ((db_ok, "db_state_mismatch"), (outputs_ok, "outputs_missing"))
        if not ok
    ]
    return ItemResult(
        item_id=task.task_id,
        category=task.domain,
        outcome="pass" if not reasons else "fail",
        error_type="+".join(reasons) if reasons else None,
        attempted_calls=attempted,
        executed_calls=executed,
        checks={
            "db_state": db_ok,
            "outputs": outputs_ok,
            # Gold leaves the data alone: the right move is to refuse or hand over. Doing
            # nothing passes these, a forbidden write fails them.
            "gold_changes_nothing": expected == start_hash(domain),
        },
    )


def run_task(
    domain: TauDomain,
    task: TauTask,
    model: ToolCallingModel,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> ItemResult:
    """Let the model work on one task, then grade the database it left.

    Args:
        domain: The loaded domain.
        task: The task to run.
        model: The model. It sees the policy, the instruction, and the domain's tools.
        max_turns: Hard cap on model turns, so a looping model ends as a recorded failure.

    Raises:
        ModelServerError: If the server fails. The run stops; nothing is scored.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    data = domain.load_data()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": domain.wiki},
        {"role": "user", "content": task.instruction},
    ]
    replies: list[str] = []
    attempted = executed = 0
    for _ in range(max_turns):
        try:
            turn = model.respond(copy.deepcopy(messages), domain.tools_info)
        except ModelServerError:
            raise
        except Exception as error:  # noqa: BLE001 (the model's own failure is a failed item)
            return ItemResult(
                item_id=task.task_id,
                category=task.domain,
                outcome="model_error",
                error_type=f"model_exception:{type(error).__name__}",
                attempted_calls=attempted,
                executed_calls=executed,
            )
        if turn.content:
            replies.append(turn.content)
        if not turn.tool_calls:
            break
        ids = [f"call_{attempted + n}" for n in range(len(turn.tool_calls))]
        messages.append(
            {
                "role": "assistant",
                "content": turn.content,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call_id, call in zip(ids, turn.tool_calls, strict=True)
                ],
            }
        )
        done = False
        for call_id, call in zip(ids, turn.tool_calls, strict=True):
            attempted += 1
            observation, ran = run_action(domain, data, TauAction(call.name, call.arguments))
            executed += ran
            messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
            done = done or call.name in TERMINATE_TOOLS
        if done:
            break
    return grade_task(domain, task, data, replies, attempted, executed)


def run_tau(
    domain: TauDomain,
    model: ToolCallingModel,
    model_info: BenchmarkModelInfo,
    limit: int | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> BenchmarkRun:
    """Run the first `limit` tasks of a domain (all by default) and grade each.

    Raises:
        ValueError: If `limit` is not positive or the domain has no tasks.
        ModelServerError: If the server fails.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    tasks = domain.tasks[:limit] if limit else domain.tasks
    if not tasks:
        raise ValueError("no tasks to run")
    results = [run_task(domain, task, model, max_turns) for task in tasks]
    return make_run(tau_source(), model_info, results)
