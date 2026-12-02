"""Save the first request body of one audit per fake, without calling a server."""

import json
import sys
from pathlib import Path

import experiments.auditor_pilot as pilot
from tunecheck.audit import openai_auditor as oa

out = Path(sys.argv[1])
bodies = []


def _post(self, body):
    bodies.append(body)
    raise oa.AuditorServerError("captured")


oa.OpenAICompatibleAuditor._post = _post
pilot.run_pilot(out, oa.auditor_model_from_env, runs=1, max_steps=20, max_tokens=150_000, pass_at=1)
(out / "bodies.json").write_text(json.dumps(bodies, indent=1, sort_keys=True))
