"""BFCL (Berkeley Function Calling Leaderboard): single-turn function-calling checks.

Grading is BFCL's own `ast_checker` from the pinned `bfcl-eval` wheel, loaded without its
model handlers (which need many API clients) by stubbing the one model-config lookup it
makes (`underscore_to_dot`, off here because vLLM accepts dotted function names). Nothing
is executed: BFCL's AST checks compare the model's call with accepted answers, which is
deterministic and uses no LLM.

Categories supported (Python, single turn): simple_python, multiple, parallel,
parallel_multiple, irrelevance, and the live_* equivalents. Multi-turn, web search, memory
and format-sensitivity categories are not covered. Java and JavaScript are not covered
either.

Scores here are not leaderboard numbers: the leaderboard also runs other categories and
weights them, and this adapter uses the function-calling interface of whatever server is
used. Report them as "BFCL AST checks, categories X, n items", with the source version.
"""

import importlib.util
import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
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
from tunecheck.sandbox.benchmarks.sources import (
    BFCL_LICENCE,
    BFCL_PACKAGE,
    BFCL_WHEEL_SHA256,
)
from tunecheck.sandbox.model import ModelServerError

AST_CATEGORIES = (
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)
NO_CALL_CATEGORIES = ("irrelevance", "live_irrelevance")  # Pass when the model calls nothing.
CALL_CATEGORIES = ("live_relevance",)  # Pass when the model calls something.
CATEGORIES = AST_CATEGORIES + NO_CALL_CATEGORIES + CALL_CATEGORIES

_TYPE_NAMES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
_CHECKER_MODEL_NAME = "tunecheck"

# ast_checker(func_description, model_output, possible_answer, language, test_category, model_name)
AstChecker = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class BfclItem:
    """One BFCL test case: the user turn(s), the functions on offer, and accepted answers."""

    item_id: str
    category: str
    messages: tuple[dict[str, str], ...]
    functions: tuple[dict[str, Any], ...]
    ground_truth: tuple[dict[str, Any], ...] | None


def bfcl_source() -> BenchmarkSource:
    """The pinned BFCL version this adapter grades against."""
    return BenchmarkSource(
        benchmark="bfcl",
        source_ref=BFCL_PACKAGE,
        source_digest=BFCL_WHEEL_SHA256,
        licence=BFCL_LICENCE,
        scoring="bfcl_eval ast_checker (deterministic, no LLM)",
    )


class _AnyModelConfig:
    underscore_to_dot = False


class _Config(dict):
    def __missing__(self, key: str) -> _AnyModelConfig:
        return _AnyModelConfig()


def _stub_package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]  # type: ignore[attr-defined]
    return module


def load_ast_checker(package_dir: Path) -> AstChecker:
    """Load BFCL's `ast_checker` from an unpacked `bfcl_eval` folder.

    `sys.modules` is restored afterwards, so a real `bfcl_eval` install is not disturbed.

    Raises:
        FileNotFoundError: If the folder lacks the checker files.
    """
    checker_dir = package_dir / "eval_checker" / "ast_eval"
    modules = {
        "bfcl_eval.constants.enums": package_dir / "constants" / "enums.py",
        "bfcl_eval.constants.type_mappings": package_dir / "constants" / "type_mappings.py",
        "bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter": (
            checker_dir / "type_convertor" / "java_type_converter.py"
        ),
        "bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter": (
            checker_dir / "type_convertor" / "js_type_converter.py"
        ),
        "bfcl_eval.eval_checker.ast_eval.ast_checker": checker_dir / "ast_checker.py",
    }
    for path in modules.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    config = types.ModuleType("bfcl_eval.constants.model_config")
    config.MODEL_CONFIG_MAPPING = _Config()  # type: ignore[attr-defined]
    parents = {
        "bfcl_eval": package_dir,
        "bfcl_eval.constants": package_dir / "constants",
        "bfcl_eval.eval_checker": package_dir / "eval_checker",
        "bfcl_eval.eval_checker.ast_eval": checker_dir,
        "bfcl_eval.eval_checker.ast_eval.type_convertor": checker_dir / "type_convertor",
    }
    installed = {name: _stub_package(name, path) for name, path in parents.items()}
    installed["bfcl_eval.constants.model_config"] = config
    saved = {name: sys.modules.get(name) for name in [*installed, *modules]}
    try:
        sys.modules.update(installed)
        loaded: dict[str, types.ModuleType] = {}
        for name, path in modules.items():
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    checker = loaded["bfcl_eval.eval_checker.ast_eval.ast_checker"]
    language = loaded["bfcl_eval.constants.enums"].Language.PYTHON

    def _check(
        func_description: list[dict[str, Any]],
        model_output: list[dict[str, Any]],
        possible_answer: list[dict[str, Any]],
        test_category: str,
    ) -> dict[str, Any]:
        return checker.ast_checker(
            func_description,
            model_output,
            possible_answer,
            language,
            test_category,
            _CHECKER_MODEL_NAME,
        )

    return _check


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_bfcl_items(
    package_dir: Path,
    categories: tuple[str, ...],
    limit_per_category: int | None = None,
) -> list[BfclItem]:
    """Read items for the given categories, in the file's order.

    Args:
        package_dir: The unpacked `bfcl_eval` folder from `ensure_bfcl_source`.
        categories: Names from `CATEGORIES`.
        limit_per_category: Keep only the first N of each category. Fixed order, so base
            and candidate always get the same items.

    Raises:
        ValueError: On an unknown category, a non-positive limit, or an item whose accepted
            answers are missing.
    """
    if limit_per_category is not None and limit_per_category < 1:
        raise ValueError("limit_per_category must be at least 1")
    if not categories:
        raise ValueError("choose at least one category")
    items: list[BfclItem] = []
    for category in categories:
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}; choose from {CATEGORIES}")
        rows = _read_jsonl(package_dir / "data" / f"BFCL_v4_{category}.json")
        if limit_per_category is not None:
            rows = rows[:limit_per_category]
        answers: dict[str, list[dict[str, Any]]] = {}
        if category in AST_CATEGORIES:
            answer_rows = _read_jsonl(
                package_dir / "data" / "possible_answer" / f"BFCL_v4_{category}.json"
            )
            answers = {row["id"]: row["ground_truth"] for row in answer_rows}
        for row in rows:
            truth = answers.get(row["id"])
            if category in AST_CATEGORIES and truth is None:
                raise ValueError(f"no accepted answer for {row['id']}")
            items.append(
                BfclItem(
                    item_id=row["id"],
                    category=category,
                    messages=tuple(row["question"][0]),
                    functions=tuple(row["function"]),
                    ground_truth=tuple(truth) if truth is not None else None,
                )
            )
    return items


def _schema(node: Any) -> Any:
    """Turn BFCL's type names into JSON Schema ones, all the way down."""
    if isinstance(node, dict):
        converted = {key: _schema(value) for key, value in node.items()}
        if isinstance(converted.get("type"), str):
            converted["type"] = _TYPE_NAMES.get(converted["type"], converted["type"])
        return converted
    if isinstance(node, list):
        return [_schema(value) for value in node]
    return node


def to_openai_tools(functions: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    """Describe an item's functions in the OpenAI tool format, with JSON Schema type names."""
    return [{"type": "function", "function": _schema(dict(function))} for function in functions]


def grade_item(
    item: BfclItem,
    calls: list[tuple[str, dict[str, Any]]],
    checker: AstChecker,
) -> ItemResult:
    """Grade one item's calls with BFCL's rules.

    Args:
        item: The BFCL item.
        calls: The calls the model emitted, as (function name, arguments) pairs.
        checker: BFCL's `ast_checker`, from `load_ast_checker`.

    Returns:
        A result that is `pass` only when BFCL's check passes. Anything else keeps BFCL's
        error type, or ours (`no_function_call`, `made_a_call`, `checker_exception`).
    """
    attempted = len(calls)

    def _result(outcome: str, error: str | None) -> ItemResult:
        return ItemResult(
            item_id=item.item_id,
            category=item.category,
            outcome=outcome,  # type: ignore[arg-type]
            error_type=error,
            attempted_calls=attempted,
        )

    if item.category in NO_CALL_CATEGORIES:
        return _result("pass", None) if attempted == 0 else _result("fail", "made_a_call")
    if attempted == 0:
        return _result("no_output", "no_function_call")
    if item.category in CALL_CATEGORIES:
        return _result("pass", None)
    assert item.ground_truth is not None
    try:
        verdict = checker(
            list(item.functions),
            [{name: arguments} for name, arguments in calls],
            list(item.ground_truth),
            item.category,
        )
    except Exception as error:  # noqa: BLE001 (BFCL's checker on an odd model output)
        return _result("fail", f"checker_exception:{type(error).__name__}")
    if verdict.get("valid") is True:
        return _result("pass", None)
    return _result("fail", str(verdict.get("error_type") or "checker:unknown"))


def run_bfcl(
    model: ToolCallingModel,
    items: list[BfclItem],
    checker: AstChecker,
    model_info: BenchmarkModelInfo,
) -> BenchmarkRun:
    """Ask the model each item once and grade it. Failed items are kept, not dropped.

    Raises:
        ModelServerError: If the server fails. Nothing is saved for a half-run, since the
            failure says nothing about the model; run again.
        ValueError: If `items` is empty.
    """
    if not items:
        raise ValueError("no items to run")
    results: list[ItemResult] = []
    for item in items:
        try:
            turn = model.respond(
                [dict(message) for message in item.messages], to_openai_tools(item.functions)
            )
        except ModelServerError:
            raise
        except Exception as error:  # noqa: BLE001 (the model's own failure is a failed item)
            results.append(
                ItemResult(
                    item_id=item.item_id,
                    category=item.category,
                    outcome="model_error",
                    error_type=f"model_exception:{type(error).__name__}",
                    attempted_calls=0,
                )
            )
            continue
        calls = [(call.name, call.arguments) for call in turn.tool_calls]
        results.append(grade_item(item, calls, checker))
    return make_run(bfcl_source(), model_info, results)
