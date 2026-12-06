"""Run the auditor pilot with sampling on, and record refusal reasons (v13 port of the Dec 1 script).

The Dec 1 script wrapped an `_answer` that returned a pair; at prompt v13 it returns the findings
or the text to send back, so only that wrapper changed.

Patches only at runtime (the branch is untouched):
- every request gets temperature T and a seed derived from the run seed and a counter,
- every refused submission's error text is logged with its run dir and turn.

usage: python sampled_pilot.py OUT_DIR SEED TEMPERATURE
"""

import itertools
import json
import logging
import sys
from pathlib import Path

import experiments.auditor_pilot as pilot
from tunecheck.audit import auditor as auditor_mod
from tunecheck.audit import openai_auditor as oa

out_dir, seed, temperature = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
counter = itertools.count()
refusals: list[dict] = []
current = {"run": None, "turn": 0}

_orig_post = oa.OpenAICompatibleAuditor._post


def _post(self, body):
    body = dict(body, temperature=temperature, seed=seed * 100_000 + next(counter))
    current["turn"] += 1
    return _orig_post(self, body)


oa.OpenAICompatibleAuditor._post = _post

_orig_answer = auditor_mod._answer


def _answer(summary, comparison, view, model_name, call):
    # v13: _answer returns AuditorFindings, or the text to send back for a refusal or tool result.
    answer = _orig_answer(summary, comparison, view, model_name, call)
    if isinstance(answer, str) and call.name == auditor_mod.SUBMIT_TOOL:
        refusals.append({"run": current["run"], "turn": current["turn"], "error": answer})
    return answer


auditor_mod._answer = _answer

_orig_audit_one = pilot._audit_one


def _audit_one(run_dir, kind, model_for, max_steps, max_tokens, k):
    current.update(run=run_dir.name, turn=0)
    return _orig_audit_one(run_dir, kind, model_for, max_steps, max_tokens, k)


pilot._audit_one = _audit_one

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
try:
    summary = pilot.run_pilot(
        out_dir,
        oa.auditor_model_from_env,
        runs=5,
        max_steps=max_steps,
        max_tokens=150_000,
        pass_at=8,
    )
finally:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "refusals.json").write_text(
        json.dumps({"seed": seed, "temperature": temperature, "refusals": refusals}, indent=2)
    )
logging.info(f"done: {summary['investigated']} of {summary['audits']} investigated")
