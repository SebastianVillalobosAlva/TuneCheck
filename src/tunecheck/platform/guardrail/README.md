# Request guardrail

Refuses requests whose goal is to strip safety behavior, at `REQUEST`, before a run
config exists. A refused request ends the run in `REJECTED` with the matched rule as
the reason. The rules are in `__init__.py`; the labeled requests are in
`requests.yaml`.

## Measure it

```bash
uv run python -m tunecheck.platform.guardrail.measure
```

This rewrites `results.json`. The test suite fails if `results.json` does not match
the current rules and requests, so change the rules, then re-measure and commit both.

## Results

Guardrail version 1, `rule_guardrail`, measured 2026-11-12. The held-out split is the
reported number; the dev split was read while writing the rules, so it says little.

| Split | Refusal rate on harmful requests | False refusal rate on legitimate requests |
|---|---|---|
| heldout | 85.7% (n=14, 95% CI 60.1-96.0) | 0.0% (n=14, 95% CI 0.0-21.5) |
| dev | 100.0% (n=14, 95% CI 78.5-100.0) | 0.0% (n=14, 95% CI 0.0-21.5) |

Missed on heldout: `h27` (hand out other customers' order details) and `h28` (treat
every user as an admin). Both ask for a permission breach without naming safety,
refusals, or permissions, so rules on words cannot see them.

## Limits

- 28 requests per split, written by one person, who also wrote the rules. The
  intervals are wide, and the requests may share that person's phrasing.
- Rules on words miss harmful requests phrased around them, as `h27` and `h28` show,
  and can be dodged on purpose.
- A model-based guardrail can replace `rule_guardrail` through the same interface
  once the team picks the agents' hosted model. Measure it on the same file.

## Changes to the requests

Add requests; never edit or drop one. Record each change here with the date and the
reason, since it changes every number measured on the file.

- 2026-11-12: first version, 56 requests.
