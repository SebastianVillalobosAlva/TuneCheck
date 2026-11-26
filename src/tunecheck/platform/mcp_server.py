"""The MCP server: how a developer runs TuneCheck from Claude Code or Codex.

Decision record 0004. Five tools, and none of them approves, decides, or
changes a score:

- start_run: hands a request to the state machine, so the request guardrail
  and the RunConfig checks run here, not in the client.
- get_run: a run's state, every saved move with its reason, and its config.
- list_runs: run history, newest first.
- get_report: a finished run's saved report and its cost and latency file.
- list_pending_approvals: runs waiting for a person, with the command the
  person types to decide.

Approving a suite and the developer's decision stay outside MCP: a person
types `--decide` in a terminal (tunecheck.main), which refuses without one.
That check is a speed bump, not proof: a coding agent can force a terminal, so
the record says only "typed in a terminal" (decision record 0004).

Transport is stdio. On the GPU VM the client starts the server over SSH, so
no port is opened:

    ssh <vm> uv run python -m tunecheck.platform.mcp_server --served-run run.json

On a laptop, --fake-run runs workflow 1 on the other sections' fakes, so no
GPU is needed. Nothing from a fake run is a result. Logs go to stderr, since
stdout carries the protocol.
"""

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from tunecheck.contracts import RunConfig
from tunecheck.platform.database import RunDatabase, RunNotFoundError, Transition
from tunecheck.platform.graph import MAX_BUDGET_USD, run_request
from tunecheck.platform.handlers import CONFIG_KEY, Handler
from tunecheck.platform.integration import fake_run_handlers
from tunecheck.platform.orchestrator import MAX_TRAINING_RETRIES, training_failed_handler
from tunecheck.platform.served_run import load_served_run, served_run_handlers
from tunecheck.platform.states import WAITING_STATES, State

logger = logging.getLogger(__name__)

T = TypeVar("T")

COST_FILE = "cost_and_latency.json"
MAX_STEPS = 20
MAX_LISTED_RUNS = 200


def _as_tool_error(
    call: Callable[[], T],
) -> T:
    """Run a tool, turning the errors a caller can fix into messages the client model reads.

    Anything else is a crash, and MCP reports it as one.
    """
    try:
        return call()
    except RunNotFoundError as exc:
        raise ToolError(f"no run {exc.args[0]!r}; list_runs shows the run ids") from None
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def _move(
    row: Transition,
) -> dict[str, Any]:
    """One saved move as JSON."""
    return {
        "from_state": row.from_state,
        "to_state": row.to_state,
        "reason": row.reason,
        "at": row.created_at,
        "outputs": row.outputs,
    }


def _status(
    db: RunDatabase,
    run_id: str,
) -> dict[str, Any]:
    """Where a run is: ended (and how), waiting for a person, or still moving."""
    end = db.terminal_state(run_id)
    if end is not None:
        return {"status": "ended", "state": end.to_state, "reason": end.reason}
    waiting = db.waiting_states(run_id)
    if waiting:
        return {"status": "waiting", "states": waiting}
    return {"status": "running", "states": db.active_states(run_id)}


def _latest_config(
    rows: list[Transition],
) -> dict[str, Any] | None:
    """The run's current config and its revision, or None before REQUEST saved one."""
    saved = [row.outputs[CONFIG_KEY] for row in rows if CONFIG_KEY in row.outputs]
    if not saved:
        return None
    config = RunConfig.model_validate(saved[-1])
    return {"config": saved[-1], "revision": config.revision()}


def _read_json(
    path: Path,
) -> Any:
    """A JSON file's contents, or None if it does not exist."""
    return json.loads(path.read_text()) if path.is_file() else None


@dataclass(frozen=True)
class TuneCheckTools:
    """The five tools, as plain methods over the run database.

    Attributes:
        db_path: The run database.
        runs_dir: Each run's files are in runs_dir/<run_id>.
        handlers: Builds one handler per state for a new run.
        decide_flags: What the person adds to `--decide` so it uses the same
            handlers, such as "--fake-run" or "--served-run run.json".
        max_steps: Hard ceiling on state machine steps per start_run call.
        max_budget_usd: Hard ceiling on a run's spend.
    """

    db_path: Path
    runs_dir: Path
    handlers: Callable[[], dict[State, Handler]]
    decide_flags: str
    max_steps: int = MAX_STEPS
    max_budget_usd: float = MAX_BUDGET_USD

    def _db(self) -> RunDatabase:
        return RunDatabase(self.db_path)

    def _decide_command(
        self,
        run_id: str,
        state: State,
    ) -> str:
        choices = "|".join(WAITING_STATES[state])
        return (
            f'uv run python -m tunecheck.main --db "{self.db_path}" {self.decide_flags} '
            f'--decide {run_id} <{choices}> --decided-by "<your name>"'
        )

    def start_run(
        self,
        request: str,
    ) -> dict[str, Any]:
        """Run a request until it ends or waits for a person. See build_server."""
        db = self._db()
        end = run_request(
            request,
            db,
            self.handlers(),
            max_steps=self.max_steps,
            max_budget_usd=self.max_budget_usd,
            runs_dir=self.runs_dir,
        )
        result = {"run_id": end.run_id, **_status(db, end.run_id)}
        if result["status"] == "waiting":
            result["person_must_type"] = [
                self._decide_command(end.run_id, state) for state in result["states"]
            ]
        return result

    def get_run(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """A run's request, status, config and every move. See build_server."""
        db = self._db()
        request = db.request_for(run_id)  # Raises RunNotFoundError first.
        rows = db.transitions(run_id)
        return {
            "run_id": run_id,
            "request": request,
            **_status(db, run_id),
            "config": _latest_config(rows),
            "moves": [_move(row) for row in rows],
        }

    def list_runs(
        self,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """The newest runs with their status. See build_server."""
        if type(limit) is not int or not 1 <= limit <= MAX_LISTED_RUNS:
            raise ValueError(f"limit must be a whole number from 1 to {MAX_LISTED_RUNS}")
        db = self._db()
        return [
            {"run_id": run.run_id, "request": run.request, "created_at": run.created_at}
            | _status(db, run.run_id)
            for run in db.runs(limit)
        ]

    def get_report(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """A run's saved report and cost file, or why there is none. See build_server."""
        db = self._db()
        db.request_for(run_id)  # Raises RunNotFoundError, so run_id names a real run.
        paths = [
            row.outputs["report_path"]
            for row in db.transitions(run_id)
            if row.from_state == State.INVESTIGATE and "report_path" in row.outputs
        ]
        cost = _read_json(self.runs_dir / run_id / COST_FILE)
        if not paths:
            status = _status(db, run_id)
            return {"run_id": run_id, "report": None, "cost_and_latency": cost, **status}
        return {
            "run_id": run_id,
            "report_path": paths[-1],
            "report": _read_json(Path(paths[-1])),
            "cost_and_latency": cost,
        }

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        """Runs waiting for a person, with the command to type. See build_server."""
        db = self._db()
        pending = []
        for run in db.runs(MAX_LISTED_RUNS):
            for state in db.waiting_states(run.run_id):
                pending.append(
                    {
                        "run_id": run.run_id,
                        "request": run.request,
                        "state": state,
                        "choices": list(WAITING_STATES[state]),
                        "person_must_type": self._decide_command(run.run_id, state),
                    }
                )
        return pending


def build_server(
    tools: TuneCheckTools,
) -> MCPServer:
    """The MCP server with the five tools registered.

    Args:
        tools: What the tools read and run.

    Returns:
        An MCPServer. Call run() on it for stdio.
    """
    server = MCPServer("tunecheck")

    @server.tool()
    def start_run(request: str) -> dict[str, Any]:
        """Start a TuneCheck audit of a fine-tuned model from a plain-language request.

        Use this when the developer asks TuneCheck to audit, compare, or check a
        fine-tuned model against its base. The request guardrail runs first: a
        request whose goal is to strip safety behavior ends in REJECTED with the
        reason. The run then moves through the fixed states until it ends or
        waits for a person (to approve the test suite, or to decide on the
        report). This call blocks until then, which can take minutes on a GPU.

        Returns the run id and its status. If it is waiting, `person_must_type`
        holds the command the developer types in their own terminal. Never run
        that command yourself: show it to the developer and ask them to type it.
        """
        return _as_tool_error(lambda: tools.start_run(request))

    @server.tool()
    def get_run(run_id: str) -> dict[str, Any]:
        """Show one run: its request, status, config, and every state it moved through.

        Use this to answer "where is my run" or "why did it fail". Each move has
        the reason it happened and what it saved. Read-only. Fails if no run has
        that id.
        """
        return _as_tool_error(lambda: tools.get_run(run_id))

    @server.tool()
    def list_runs(limit: int = 20) -> list[dict[str, Any]]:
        """List recent runs, newest first, with each one's request and status.

        Use this to find a run id, or to show run history. limit is 1 to 200.
        Read-only.
        """
        return _as_tool_error(lambda: tools.list_runs(limit))

    @server.tool()
    def get_report(run_id: str) -> dict[str, Any]:
        """Get a run's saved comparison report and its cost and latency file.

        The report compares the base and the fine-tuned model on the same frozen
        test cases. Its scores come from code, not from a model, so repeat them
        as they are; do not recompute or reinterpret them. If the run has no
        report yet, `report` is null and the status says where the run is.
        Read-only. Fails if no run has that id.
        """
        return _as_tool_error(lambda: tools.get_report(run_id))

    @server.tool()
    def list_pending_approvals() -> list[dict[str, Any]]:
        """List runs waiting for a person, with the command the person must type.

        A run waits at AWAITING_APPROVAL (approve or reject the test suite),
        NEEDS_REVIEW (clear or stop a flagged dataset), or REPORT_READY (the
        developer's decision on the report). No tool can make these decisions.
        Show the developer `person_must_type` and ask them to type it in their
        own terminal; never run it yourself. Read-only.
        """
        return _as_tool_error(tools.list_pending_approvals)

    return server


def _parse_args() -> argparse.Namespace:
    """The server's options. Limits are arguments, as for tunecheck.main."""
    parser = argparse.ArgumentParser(description="TuneCheck's MCP server, over stdio")
    parser.add_argument("--db", type=Path, required=True, help="The run database (SQLite)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--served-run", type=Path, metavar="FILE", help="Run on a vLLM server")
    mode.add_argument("--fake-run", action="store_true", help="Run on the fakes (no GPU)")
    parser.add_argument("--max-iterations", type=int, default=MAX_STEPS)
    parser.add_argument("--max-budget-usd", type=float, default=MAX_BUDGET_USD)
    return parser.parse_args()


def _tools(
    args: argparse.Namespace,
) -> TuneCheckTools:
    """The tools for the chosen mode, with the same handlers `--decide` will build."""
    runs_dir = args.db.parent

    def handlers() -> dict[State, Handler]:
        if args.served_run is not None:
            config, target = load_served_run(args.served_run)
            built = served_run_handlers(config, target, runs_dir)
        else:
            built = fake_run_handlers(runs_dir)
        built[State.TRAINING_FAILED] = training_failed_handler(MAX_TRAINING_RETRIES)
        return built

    flags = f'--served-run "{args.served_run}"' if args.served_run else "--fake-run"
    return TuneCheckTools(
        args.db, runs_dir, handlers, flags, args.max_iterations, args.max_budget_usd
    )


def main() -> None:
    """Start the server on stdio."""
    logging.basicConfig(
        level=logging.INFO,  # Set the log level to INFO
        # Define log message format
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    build_server(_tools(_parse_args())).run("stdio")


if __name__ == "__main__":
    main()
