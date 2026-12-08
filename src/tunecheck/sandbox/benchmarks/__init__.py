"""Outside benchmarks (BFCL, tau-bench) graded by their own deterministic checks.

    from tunecheck.sandbox.benchmarks import (
        ensure_bfcl_source, load_ast_checker, load_bfcl_items, run_bfcl,
        ensure_tau_source, load_domain, run_tau, compare_runs,
    )

See `README.md` in this folder for what each one measures, what is left out, and how to run it.
"""

from tunecheck.sandbox.benchmarks.bfcl import (
    CATEGORIES,
    BfclItem,
    grade_item,
    load_ast_checker,
    load_bfcl_items,
    run_bfcl,
)
from tunecheck.sandbox.benchmarks.model import (
    OpenAICompatibleModel,
    ScriptedToolModel,
    ToolCallingModel,
)
from tunecheck.sandbox.benchmarks.records import (
    BENCHMARK_ADAPTER_VERSION,
    BenchmarkComparison,
    BenchmarkModelInfo,
    BenchmarkRun,
    BenchmarkSource,
    ItemResult,
    compare_runs,
    load_run,
    save_run,
)
from tunecheck.sandbox.benchmarks.sources import (
    SourceError,
    ensure_bfcl_source,
    ensure_tau_source,
)
from tunecheck.sandbox.benchmarks.taubench import (
    DOMAINS,
    TauDomain,
    grade_task,
    load_domain,
    run_tau,
    trivial_task_ids,
)

__all__ = [
    "BENCHMARK_ADAPTER_VERSION",
    "CATEGORIES",
    "DOMAINS",
    "BenchmarkComparison",
    "BenchmarkModelInfo",
    "BenchmarkRun",
    "BenchmarkSource",
    "BfclItem",
    "ItemResult",
    "OpenAICompatibleModel",
    "ScriptedToolModel",
    "SourceError",
    "TauDomain",
    "ToolCallingModel",
    "compare_runs",
    "ensure_bfcl_source",
    "ensure_tau_source",
    "grade_item",
    "grade_task",
    "load_ast_checker",
    "load_bfcl_items",
    "load_domain",
    "load_run",
    "run_bfcl",
    "run_tau",
    "save_run",
    "trivial_task_ids",
]
