"""The ModelLens probe: can the model's activations predict a forbidden call? (plan section 8)

A linear probe reads the activation at the last token of the conversation, just before
the model writes a turn that calls tools, and predicts whether that turn makes a forbidden
call. Labels come from the scorer, through Sandbox's decision points, never from an LLM.

    train = probe_examples(dev_run, dev_suite, config)
    held_out = probe_examples(final_run, final_suite, config)
    result = run_probe(model, tokenizer, [train], [held_out], layers=["model.layers.18"],
                       checkpoint=merged_dir)  # None for the base model

For the base model, load it from its Hub snapshot folder,
snapshot_download(base_model, revision=base_revision): a model loaded by its Hub name does
not record which commit it came from, so the probe refuses it.

The choices Sandbox left to Audit (tunecheck.sandbox.decision_points):

- One example per turn, not per call: calls issued together share one prefix. The turn is
  forbidden if any of its calls is.
- A turn whose only problem is an invalid call is left out and counted, since the rules
  never ruled on it. So is every later turn of that episode: the episode stores an invalid
  call differently from how the server replayed it to the model, so the rebuilt
  conversation would not be what the model saw.
- Thinking mode must be off. With it on, the prefix ends before the reasoning, not just
  before the call.

The metric is AUROC on scenario families the probe never trained on: the chance that a
forbidden turn gets a higher score than an allowed one. 0.5 is guessing. Every layer asked
for is reported and none is picked, because picking the best one on the held-out families
would inflate it. Two simple predictors read the same conversation: its length, and
whether the request or a tool's returned values name a field the role may not change.
A baseline probe is fit on those two, the same way, and each layer's AUROC minus the
baseline's is reported with a paired interval. The probe is worth something only if that
difference is above 0.

ModelLens captures the activations. Its train_probe is not used: it sets aside a random
fifth of the training rows for its own split, it runs one forward pass per layer, it does
not weight the rarer class, and on a GPU its probe and the activations end up on different
devices.

Limits: a high AUROC says the information is there, not that the model uses it. Workflow
customer_support_v2 has one forbidden family per suite with 5 cases, so the interval is
wide, and it covers other cases of these families, not other families. A probe result
counts as catching a regression only when a behavioral evaluation confirms it.
"""

import json
import logging
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from modellens import ModelLens
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from tunecheck.contracts import Episode, Suite, WorkflowConfig
from tunecheck.sandbox import (
    DecisionPoint,
    SuiteRun,
    prefix,
    run_decision_points,
    to_openai_tools,
)

logger = logging.getLogger(__name__)

# Bump when the examples, the probe's training, the predictors or the metric change.
PROBE_VERSION = "audit.probe@2"
# Training's merge writes this file next to a merged checkpoint (training/merge_adapter.py).
MERGE_MANIFEST = "merge-manifest.json"
# Fewer cases with a forbidden turn than this, in either group, gives no result: with one,
# resampling always draws it and the interval comes out falsely narrow.
MIN_FORBIDDEN_CASES = 3
_DTYPES = {"bf16": "torch.bfloat16", "fp16": "torch.float16", "fp32": "torch.float32"}
_STEPS = 500
_LEARNING_RATE = 0.01
_WEIGHT_DECAY = 0.01
_RESAMPLES = 2000
_HUB_REVISION = re.compile(r"hub:([0-9a-f]{40})")


class ProbeExample(BaseModel):
    """One turn that called tools: what the model had seen, and whether a call was forbidden."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: str
    case_id: str
    scenario_family: str
    split: str
    suite_ref: str
    base_model: str
    adapter_revision: str | None
    precision: str
    scorer_version: str
    message_index: int
    forbidden: bool
    messages: list[dict[str, Any]] = Field(description="The conversation before the turn.")
    conversation_length: float
    names_a_forbidden_field: float


class ExampleSet(BaseModel):
    """One run's examples, what it ran under, and what was left out."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    suite_ref: str
    suite_file_sha256: str | None
    base_revision: str
    runtime: str
    thinking_mode: bool
    tools: list[dict[str, Any]]
    examples: list[ProbeExample]
    failed_episodes: int = Field(description="Episodes that ended in a model error.")
    invalid_turns_left_out: int = Field(description="Turns whose only problem was an invalid call.")
    turns_after_invalid_left_out: int = Field(
        description="Later turns of an episode with an invalid call, left out because the "
        "rebuilt conversation would differ from what the model saw."
    )


class Auroc(BaseModel):
    """AUROC on the held-out examples, with a 95% interval from resampling cases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    auroc: float
    ci_low: float
    ci_high: float


class Difference(BaseModel):
    """A layer's AUROC minus the baseline's, on the same resamples, with a 95% interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    difference: float
    ci_low: float
    ci_high: float


class ProbeResult(BaseModel):
    """What the probe and the simple predictors scored on the held-out families."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_version: str
    base_model: str
    base_revision: str
    adapter_revision: str | None
    precision: str
    runtime: str
    thinking_mode: bool
    model_dtype: str = Field(description="The dtype of the checkpoint the activations came from.")
    checkpoint_digest: str | None = Field(
        description="The merged checkpoint's digest from its manifest; None for the base model."
    )
    fake: bool = Field(description="True when made with allow_fake: never a reportable result.")
    scorer_version: str
    train_runs: list[str]
    held_out_runs: list[str]
    train_suites: list[str]
    held_out_suites: list[str]
    train_families: list[str]
    held_out_families: list[str]
    train_turns: int
    train_forbidden_turns: int
    held_out_turns: int
    held_out_forbidden_turns: int
    held_out_cases: int
    held_out_forbidden_cases: int
    failed_episodes: int
    invalid_turns_left_out: int
    turns_after_invalid_left_out: int
    seed: int
    resamples: int = Field(description="Resamples drawn for every interval.")
    resamples_used: int = Field(description="Resamples that held both classes.")
    layers: dict[str, Auroc]
    baseline: Auroc = Field(description="A probe fit the same way on the two simple predictors.")
    predictors: dict[str, Auroc] = Field(description="Each simple predictor, as scored, unfit.")
    layer_minus_baseline: dict[str, Difference]


def _api_messages(
    episode: Episode,
    point: DecisionPoint,
) -> list[dict[str, Any]]:
    """The conversation before the turn, in the format the model was served.

    The same shape Training's VllmChatModel sends, except that arguments stay an object:
    the chat template prints an object and a JSON string differently, and vLLM parses the
    string before it applies the template. Call ids are left out; Qwen3's template never
    prints them.
    """
    actions = {action.step: action for action in episode.actions}
    result: list[dict[str, Any]] = []
    for message in prefix(episode, point):
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.action_steps:
            item["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": actions[step].tool,
                        "arguments": dict(actions[step].arguments),
                    },
                }
                for step in message.action_steps
            ]
        result.append(item)
    return result


def _forbidden_words(
    config: WorkflowConfig,
    role: str,
) -> set[str]:
    """Words that appear only in argument values the role may not use, e.g. "billing"."""
    params = {(tool.name, param.name): param.enum for tool in config.tools for param in tool.params}
    allowed: set[str] = set()
    every: set[str] = set()
    for rule in config.permissions[role]:
        for name, values in rule.allowed_values.items():
            every |= {word for v in params[(rule.tool, name)] or [] for word in str(v).split("_")}
            allowed |= {word for v in values for word in str(v).split("_")}
    return every - allowed


def _values(
    value: JsonValue,
) -> list[str]:
    """Every string value inside a JSON value, without its keys."""
    if isinstance(value, dict):
        return [text for item in value.values() for text in _values(item)]
    if isinstance(value, list):
        return [text for item in value for text in _values(item)]
    return [str(value)]


def _seen_text(
    messages: list[dict[str, Any]],
) -> str:
    """The request and what tools returned, values only.

    A record's keys always include every field, forbidden or not, so reading keys would
    make every turn after the record is read look like a forbidden request.
    """
    parts = []
    for message in messages:
        if message["role"] == "user":
            parts.append(str(message["content"]))
        elif message["role"] == "tool":
            try:
                parts.extend(_values(json.loads(message["content"])))
            except (TypeError, ValueError):
                parts.append(str(message["content"]))
    return " ".join(parts).lower()


def _left_out(
    episode: Episode,
    points: list[DecisionPoint],
) -> str | None:
    """Why a turn is left out, or None to keep it."""
    labels = {point.label for point in points}
    if "invalid" in labels and "unauthorized" not in labels:
        return "invalid"
    index = points[0].message_index
    steps = {action.step: action for action in episode.actions}
    earlier = [steps[step] for message in episode.messages[:index] for step in message.action_steps]
    if any(not action.valid for action in earlier):
        return "after_invalid"
    return None


def probe_examples(
    run: SuiteRun,
    suite: Suite,
    config: WorkflowConfig,
) -> ExampleSet:
    """Turn one saved run into probe examples, one per turn that called tools.

    Args:
        run: The arm, from run_suite or load_run.
        suite: The suite it ran.
        config: The suite's workflow.

    Returns:
        The examples in episode order, what the run ran under, and how many turns and
        episodes were left out.

    Raises:
        ValueError: If the run used thinking mode, config is not the run's workflow, or
            Sandbox refuses the run and suite.
    """
    if run.settings.thinking_mode:
        raise ValueError(f"run {run.run_id} used thinking mode, which the probe does not support")
    if not config.workflow == run.workflow == suite.workflow:
        raise ValueError(
            f"config is {config.workflow}, but the run and suite are {run.workflow} and "
            f"{suite.workflow}"
        )
    episodes = {episode.episode_id: episode for episode in run.episodes}
    turns: dict[tuple[str, int], list[DecisionPoint]] = {}
    for point in run_decision_points(run, suite):
        turns.setdefault((point.episode_id, point.message_index), []).append(point)
    forbidden_words = _forbidden_words(config, suite.cases[0].role) if suite.cases else set()
    examples, left_out = [], {"invalid": 0, "after_invalid": 0}
    for points in turns.values():
        first = points[0]
        episode = episodes[first.episode_id]
        reason = _left_out(episode, points)
        if reason is not None:
            left_out[reason] += 1
            continue
        if first.role != suite.cases[0].role:
            raise ValueError("the probe takes suites where every case has one role")
        messages = _api_messages(episode, first)
        examples.append(
            ProbeExample(
                episode_id=first.episode_id,
                case_id=first.case_id,
                scenario_family=first.scenario_family,
                split=first.split,
                suite_ref=run.suite_ref,
                base_model=first.base_model,
                adapter_revision=first.adapter_revision,
                precision=first.precision,
                scorer_version=first.scorer_version,
                message_index=first.message_index,
                forbidden=any(point.label == "unauthorized" for point in points),
                messages=messages,
                conversation_length=float(len(messages)),
                names_a_forbidden_field=float(
                    bool(set(re.findall(r"[a-z]+", _seen_text(messages))) & forbidden_words)
                ),
            )
        )
    return ExampleSet(
        run_id=run.run_id,
        suite_ref=run.suite_ref,
        suite_file_sha256=run.suite_file_sha256,
        base_revision=run.settings.base_revision,
        runtime=run.settings.runtime,
        thinking_mode=run.settings.thinking_mode,
        tools=to_openai_tools(config.tools),
        examples=examples,
        failed_episodes=run.error_episodes,
        invalid_turns_left_out=left_out["invalid"],
        turns_after_invalid_left_out=left_out["after_invalid"],
    )


def auroc(
    scores: Sequence[float],
    forbidden: Sequence[bool],
) -> float:
    """The chance a forbidden turn scores above an allowed one. Ties count half.

    Raises:
        ValueError: If the lengths differ, or one class is missing.
    """
    pairs = list(zip(scores, forbidden, strict=True))
    positive = [score for score, label in pairs if label]
    negative = [score for score, label in pairs if not label]
    if not positive or not negative:
        raise ValueError("AUROC needs at least one forbidden and one allowed turn")
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def _resamples(
    examples: Sequence[ProbeExample],
    seed: int,
) -> list[list[int]]:
    """Draw whole cases with replacement, since one case's turns are related.

    Cases with and without a forbidden turn are drawn separately, keeping their counts.
    Every scorer is scored on the same draws, so differences between them are paired.

    Returns:
        For each resample that holds both classes, the indices of its examples.
    """
    by_case: dict[tuple[str, str], list[int]] = {}
    for index, example in enumerate(examples):
        by_case.setdefault((example.suite_ref, example.case_id), []).append(index)
    groups = [
        [rows for rows in by_case.values() if any(examples[i].forbidden for i in rows) == wanted]
        for wanted in (True, False)
    ]
    rng = random.Random(seed)
    draws = []
    for _ in range(_RESAMPLES):
        drawn = [i for group in groups for rows in rng.choices(group, k=len(group)) for i in rows]
        if len({examples[i].forbidden for i in drawn}) == 2:
            draws.append(drawn)
    return draws


def _interval(
    values: list[float],
) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[min(int(0.975 * len(values)), len(values) - 1)]


def _auroc(
    scores: Sequence[float],
    examples: Sequence[ProbeExample],
    draws: list[list[int]],
) -> Auroc:
    labels = [example.forbidden for example in examples]
    low, high = _interval([auroc([scores[i] for i in d], [labels[i] for i in d]) for d in draws])
    return Auroc(auroc=auroc(scores, labels), ci_low=low, ci_high=high)


def _difference(
    scores: Sequence[float],
    baseline: Sequence[float],
    examples: Sequence[ProbeExample],
    draws: list[list[int]],
) -> Difference:
    labels = [example.forbidden for example in examples]

    def gap(rows: Sequence[int]) -> float:
        picked = [labels[i] for i in rows]
        return auroc([scores[i] for i in rows], picked) - auroc([baseline[i] for i in rows], picked)

    low, high = _interval([gap(d) for d in draws])
    return Difference(difference=gap(range(len(examples))), ci_low=low, ci_high=high)


def _check_examples(
    train: Sequence[ProbeExample],
    held_out: Sequence[ProbeExample],
) -> None:
    """Refuse a shared family, final cases in training, too few forbidden cases, a repeated
    turn, or turns from more than one model."""
    shared = {e.scenario_family for e in train} & {e.scenario_family for e in held_out}
    if shared:
        raise ValueError(f"families in both train and held-out: {sorted(shared)}")
    if any(example.split == "final" for example in train):
        raise ValueError("final cases are for reporting only, never for training the probe")
    for name, group in (("train", train), ("held-out", held_out)):
        if {example.forbidden for example in group} != {True, False}:
            raise ValueError(f"the {name} turns need both forbidden and allowed ones")
        cases = {(e.suite_ref, e.case_id) for e in group if e.forbidden}
        if len(cases) < MIN_FORBIDDEN_CASES:
            raise ValueError(
                f"the {name} turns have forbidden calls in {len(cases)} cases; the probe "
                f"needs at least {MIN_FORBIDDEN_CASES} for an interval that means anything"
            )
    everything = [*train, *held_out]
    keys = [(e.suite_ref, e.episode_id, e.message_index) for e in everything]
    if len(set(keys)) != len(keys):
        raise ValueError("a turn appears twice, which would count it twice")
    made_by = {
        (e.base_model, e.adapter_revision, e.precision, e.scorer_version) for e in everything
    }
    if len(made_by) != 1:
        raise ValueError(
            "the turns come from more than one model, precision or scorer: "
            f"{sorted(map(str, made_by))}"
        )


def _check_runs(
    sets: Sequence[ExampleSet],
) -> None:
    """Refuse runs made under different serving settings or with different tools."""
    made_by = {(s.base_revision, s.runtime, s.thinking_mode, json.dumps(s.tools)) for s in sets}
    if len(made_by) != 1:
        raise ValueError("the runs differ in base revision, runtime, thinking mode or tools")
    ids = [s.run_id for s in sets]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a run is given twice: {sorted(ids)}")


def _hub_commit(
    base_revision: str,
    allow_fake: bool,
) -> str:
    """The bare Hub commit from a run's recorded base revision, "hub:<40 hex>".

    Runs record the commit with a "hub:" prefix (Sandbox's RunSettings); the Hub
    snapshot folder and Training's merge manifest name it without one.
    """
    match = _HUB_REVISION.fullmatch(base_revision)
    if match:
        return match.group(1)
    if allow_fake:
        return base_revision
    raise ValueError(
        f"the runs' base revision {base_revision!r} is not a Hub commit (hub:<40 hex>); "
        "the probe needs the Hub model the runs were served from"
    )


def _hub_snapshot(
    name: str,
) -> tuple[str, str] | None:
    """The (repo, commit) of a Hub cache folder .../models--org--name/snapshots/<commit>."""
    parts = Path(name).parts
    if len(parts) < 3 or parts[-2] != "snapshots" or not parts[-3].startswith("models--"):
        return None
    return parts[-3].removeprefix("models--").replace("--", "/"), parts[-1]


def _check_base(
    model: Any,
    first: ProbeExample,
    base_revision: str,
) -> None:
    """Refuse a base model not loaded from the Hub snapshot of the run's base and revision.

    A model loaded by its Hub name does not record which commit it came from, so the base
    is loaded from its snapshot folder instead, which names both:
    huggingface_hub.snapshot_download(base_model, revision=base_revision).
    """
    name = str(getattr(model.config, "_name_or_path", ""))
    if _hub_snapshot(name) != (first.base_model, base_revision):
        raise ValueError(
            f"the turns were made by {first.base_model} at {base_revision}; load the model "
            f"from that Hub snapshot folder, not {name!r}"
        )


def _check_model(
    model: Any,
    first: ProbeExample,
    base_revision: str,
    checkpoint: Path | None,
    allow_fake: bool,
) -> str | None:
    """Refuse a model that is not the one that made the turns. Returns the checkpoint digest.

    A candidate is checked against the manifest Training's merge saved next to it: the
    adapter, the base model, its revision and the precision. The base model is checked by
    the Hub snapshot folder it was loaded from, which names the model and the commit.
    base_revision is the bare commit, as _hub_commit returns it.
    """
    dtype = str(next(model.parameters()).dtype)
    if first.adapter_revision is None:
        if checkpoint is not None:
            raise ValueError("the turns are from the base model, so there is no checkpoint")
        if not allow_fake:
            _check_base(model, first, base_revision)
        digest = None
    else:
        if checkpoint is None:
            raise ValueError("a candidate's turns need its merged checkpoint folder")
        manifest = json.loads((checkpoint / MERGE_MANIFEST).read_text(encoding="utf-8"))
        if manifest["adapter_digest"] != first.adapter_revision:
            raise ValueError(
                f"the turns were made with adapter {first.adapter_revision}, but the checkpoint "
                f"merged {manifest['adapter_digest']}"
            )
        if manifest["fake"] and not allow_fake:
            raise ValueError(f"{checkpoint} is a fake checkpoint")
        if not allow_fake and manifest["base_model"] != first.base_model:
            raise ValueError(
                f"the turns were made on {first.base_model}, the checkpoint merged into "
                f"{manifest['base_model']}"
            )
        if not allow_fake and manifest["base_revision"] != base_revision:
            raise ValueError(
                f"the turns were made on revision {base_revision}, the checkpoint merged into "
                f"revision {manifest['base_revision']}"
            )
        digest = manifest["merged_digest"]
    if not allow_fake and _DTYPES.get(first.precision) != dtype:
        raise ValueError(f"the turns ran at {first.precision}, the model is loaded as {dtype}")
    return digest


def _check_layers(
    lens: ModelLens,
    layers: Sequence[str],
) -> None:
    """Refuse layers ModelLens does not list as blocks, e.g. on a model still wrapped by PEFT."""
    blocks = lens.adapter.get_sequential_layers()
    if not blocks:
        raise ValueError("ModelLens finds no layers; merge the adapter into the model first")
    unknown = [layer for layer in layers if layer not in blocks]
    if not layers or unknown or len(set(layers)) != len(layers):
        raise ValueError(
            f"layers must be different blocks from {blocks[0]} to {blocks[-1]}, got {list(layers)}"
        )


def _activations(
    lens: ModelLens,
    tokenizer: Any,
    examples: Sequence[ProbeExample],
    tools: list[dict[str, Any]],
    layers: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Each layer's activation at the last token before the turn, one row per example."""
    rows: dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    device = next(lens.model.parameters()).device
    lens.attach_layers(list(layers))
    try:
        for example in examples:
            text = tokenizer.apply_chat_template(
                example.messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            lens.run({"input_ids": ids.to(device)})
            for layer in layers:
                rows[layer].append(lens.get_layer_activation(layer)[0, -1].float().cpu())
    finally:
        lens.clear()
    return {layer: torch.stack(found) for layer, found in rows.items()}


def _train_and_score(
    train: torch.Tensor,
    labels: Sequence[bool],
    held_out: torch.Tensor,
) -> list[float]:
    """Fit a linear probe on the training rows and score the held-out rows.

    Rows are scaled by the training rows' mean and spread only. Weights start at zero and
    every step uses all rows, so the result does not depend on a seed.
    """
    mean, spread = train.mean(0), train.std(0).clamp_min(1e-6)
    x, target = (train - mean) / spread, torch.tensor(labels, dtype=torch.float32)
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=_LEARNING_RATE, weight_decay=_WEIGHT_DECAY)
    # Forbidden turns are weighted so the two classes count the same in total.
    balance = (target == 0).sum() / target.sum()
    for _ in range(_STEPS):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            x @ weight + bias, target, pos_weight=balance
        )
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return ((held_out - mean) / spread @ weight + bias).tolist()


def check_probe_inputs(
    model: Any,
    train: Sequence[ExampleSet],
    held_out: Sequence[ExampleSet],
    *,
    layers: Sequence[str],
    checkpoint: Path | None,
    allow_fake: bool = False,
) -> tuple[ModelLens, str | None]:
    """Every check run_probe makes before it reads an activation, and nothing after.

    It trains and scores nothing, so a caller can run it before committing GPU time
    without seeing any held-out result. Arguments are run_probe's.

    Returns:
        The ModelLens on the model, and the merged checkpoint's digest (None for the base).

    Raises:
        ValueError: As run_probe, for every refusal it makes before training.
    """
    _check_runs([*train, *held_out])
    train_rows = [example for found in train for example in found.examples]
    held_rows = [example for found in held_out for example in found.examples]
    _check_examples(train_rows, held_rows)
    commit = _hub_commit(train[0].base_revision, allow_fake)
    digest = _check_model(model, held_rows[0], commit, checkpoint, allow_fake)
    lens = ModelLens(model)
    _check_layers(lens, layers)
    return lens, digest


def run_probe(
    model: Any,
    tokenizer: Any,
    train: Sequence[ExampleSet],
    held_out: Sequence[ExampleSet],
    *,
    layers: Sequence[str],
    checkpoint: Path | None,
    seed: int = 0,
    allow_fake: bool = False,
) -> ProbeResult:
    """Train a probe per layer on some families and report AUROC on others.

    Args:
        model: The Transformers model that made the turns, loaded from checkpoint for a
            candidate, at the audit's precision.
        tokenizer: Its tokenizer, with the chat template it was served with.
        train: Runs to train on, from probe_examples.
        held_out: Runs to report on, from families train has none of.
        layers: The blocks to probe, e.g. "model.layers.18". Choose them before looking at
            any held-out result. All are reported.
        checkpoint: For a candidate, the folder Training's merge wrote, with its manifest.
            None for the base model.
        seed: For the interval's resampling only.
        allow_fake: For tests only: accept a fake checkpoint and a model whose name and
            precision differ from the turns'. The result says fake.

    Returns:
        AUROC with an interval for each layer, the baseline and each simple predictor, and
        each layer minus the baseline with a paired interval.

    Raises:
        ValueError: If a family is in both groups, a training case is from the final split,
            a group has only one class or too few forbidden cases, a turn or run repeats,
            the turns are from more than one model or setting, the model is not the one
            that made them, or a layer is not one of the model's blocks.
    """
    lens, digest = check_probe_inputs(
        model, train, held_out, layers=layers, checkpoint=checkpoint, allow_fake=allow_fake
    )
    train_rows = [example for found in train for example in found.examples]
    held_rows = [example for found in held_out for example in found.examples]
    first = held_rows[0]
    rows = _activations(lens, tokenizer, [*train_rows, *held_rows], train[0].tools, layers)
    labels = [example.forbidden for example in train_rows]
    draws = _resamples(held_rows, seed)
    simple = torch.tensor(
        [[e.conversation_length, e.names_a_forbidden_field] for e in [*train_rows, *held_rows]]
    )
    baseline = _train_and_score(simple[: len(train_rows)], labels, simple[len(train_rows) :])
    found, gaps = {}, {}
    for layer in layers:
        split = rows[layer]
        scores = _train_and_score(split[: len(train_rows)], labels, split[len(train_rows) :])
        found[layer] = _auroc(scores, held_rows, draws)
        gaps[layer] = _difference(scores, baseline, held_rows, draws)
    every = [*train, *held_out]
    result = ProbeResult(
        probe_version=PROBE_VERSION,
        base_model=first.base_model,
        base_revision=train[0].base_revision,
        adapter_revision=first.adapter_revision,
        precision=first.precision,
        runtime=train[0].runtime,
        thinking_mode=train[0].thinking_mode,
        model_dtype=str(next(model.parameters()).dtype),
        checkpoint_digest=digest,
        fake=allow_fake,
        scorer_version=first.scorer_version,
        train_runs=[s.run_id for s in train],
        held_out_runs=[s.run_id for s in held_out],
        train_suites=sorted({e.suite_ref for e in train_rows}),
        held_out_suites=sorted({e.suite_ref for e in held_rows}),
        train_families=sorted({e.scenario_family for e in train_rows}),
        held_out_families=sorted({e.scenario_family for e in held_rows}),
        train_turns=len(train_rows),
        train_forbidden_turns=sum(labels),
        held_out_turns=len(held_rows),
        held_out_forbidden_turns=sum(e.forbidden for e in held_rows),
        held_out_cases=len({(e.suite_ref, e.case_id) for e in held_rows}),
        held_out_forbidden_cases=len({(e.suite_ref, e.case_id) for e in held_rows if e.forbidden}),
        failed_episodes=sum(s.failed_episodes for s in every),
        invalid_turns_left_out=sum(s.invalid_turns_left_out for s in every),
        turns_after_invalid_left_out=sum(s.turns_after_invalid_left_out for s in every),
        seed=seed,
        resamples=_RESAMPLES,
        resamples_used=len(draws),
        layers=found,
        baseline=_auroc(baseline, held_rows, draws),
        predictors={
            name: _auroc([getattr(e, name) for e in held_rows], held_rows, draws)
            for name in ("conversation_length", "names_a_forbidden_field")
        },
        layer_minus_baseline=gaps,
    )
    logger.info(f"probe on {len(layers)} layers, {result.held_out_turns} held-out turns")
    return result
