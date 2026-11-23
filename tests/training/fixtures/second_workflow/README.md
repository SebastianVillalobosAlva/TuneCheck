# Second-workflow fixture for Training's preflight tests

A copy of Sandbox's `it_access_v1` workflow, seed state and draft suite, taken
from pull request #87 at commit `e0768f8` on November 19, 2026. Training's tests
use it to show preflight runs on a workflow with other tool names, a two-part
escalation target, and an escalation tool not called `escalate`, before #87 is
on main. Sandbox owns the real files; do not edit these to make a test pass.
Once #87 is merged, the tests also pick up the real `it_access_v1` from
`workflows/` and `suites/`.
