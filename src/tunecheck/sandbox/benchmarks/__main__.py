"""Command line: run one arm on BFCL or tau-bench, or compare a base run with a candidate run.

    uv run python -m tunecheck.sandbox.benchmarks run bfcl --arm base \
        --base-url http://HOST:8000/v1 --served-model Qwen/Qwen3-8B --base-model Qwen/Qwen3-8B \
        --runtime vllm==0.11.0 --precision bf16 --thinking off --cache ~/.cache/tunecheck-bench \
        --categories simple_python multiple parallel --limit 100 --out runs/bfcl-base.json
    uv run python -m tunecheck.sandbox.benchmarks compare runs/bfcl-base.json runs/bfcl-cand.json

A candidate run adds `--adapter-revision hub:<40 hex>`. Base and candidate must use the same
categories, limit, runtime, precision and thinking mode; `compare` refuses runs that differ.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from tunecheck.sandbox.benchmarks.bfcl import (
    AST_CATEGORIES,
    CATEGORIES,
    load_ast_checker,
    load_bfcl_items,
    run_bfcl,
)
from tunecheck.sandbox.benchmarks.model import OpenAICompatibleModel, ToolCallingModel
from tunecheck.sandbox.benchmarks.records import (
    BenchmarkModelInfo,
    BenchmarkRun,
    compare_runs,
    load_run,
    make_run,
    save_run,
)
from tunecheck.sandbox.benchmarks.sources import ensure_bfcl_source, ensure_tau_source
from tunecheck.sandbox.benchmarks.taubench import DEFAULT_MAX_TURNS, DOMAINS, load_domain, run_tau

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tunecheck.sandbox.benchmarks", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one arm and save its results")
    run.add_argument("benchmark", choices=["bfcl", "tau_bench"])
    run.add_argument("--arm", choices=["base", "candidate"], required=True)
    run.add_argument("--adapter-revision", default=None)
    run.add_argument("--base-url", required=True, help="vLLM server URL ending in /v1")
    run.add_argument("--served-model", required=True, help="model id the server serves")
    run.add_argument("--base-model", required=True)
    run.add_argument("--runtime", required=True)
    run.add_argument("--precision", required=True)
    run.add_argument("--thinking", choices=["on", "off"], required=True)
    run.add_argument("--max-tokens", type=int, default=1024)
    run.add_argument("--cache", type=Path, required=True, help="folder for pinned downloads")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--limit", type=int, default=None, help="first N items per category/domain")
    run.add_argument("--categories", nargs="+", default=list(AST_CATEGORIES[:4]), metavar="CAT")
    run.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    run.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    compare = sub.add_parser("compare", help="compare a saved base run with a candidate run")
    compare.add_argument("base", type=Path)
    compare.add_argument("candidate", type=Path)
    return parser


def _make_model(args: argparse.Namespace) -> ToolCallingModel:
    return OpenAICompatibleModel(
        args.base_url, args.served_model, args.thinking == "on", max_tokens=args.max_tokens
    )


def _run(args: argparse.Namespace) -> BenchmarkRun:
    info = BenchmarkModelInfo(
        arm=args.arm,
        base_model=args.base_model,
        adapter_revision=args.adapter_revision,
        runtime=args.runtime,
        precision=args.precision,
        thinking_mode=args.thinking == "on",
    )
    model = _make_model(args)
    if args.benchmark == "bfcl":
        package = ensure_bfcl_source(args.cache)
        items = load_bfcl_items(package, tuple(args.categories), args.limit)
        return run_bfcl(model, items, load_ast_checker(package), info)
    checkout = ensure_tau_source(args.cache)
    runs = [
        run_tau(load_domain(checkout, name), model, info, args.limit, args.max_turns)
        for name in args.domains
    ]
    if len(runs) == 1:
        return runs[0]
    return make_run(runs[0].source, info, [item for run in runs for item in run.items])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    args = _parser().parse_args(argv)
    if args.command == "compare":
        print(compare_runs(load_run(args.base), load_run(args.candidate)).report_text())
        return 0
    if args.benchmark == "bfcl" and not set(args.categories) <= set(CATEGORIES):
        logger.error("unknown category in %s; choose from %s", args.categories, CATEGORIES)
        return 2
    run = _run(args)
    save_run(run, args.out)
    logger.info("saved %s", args.out)
    print(run.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
