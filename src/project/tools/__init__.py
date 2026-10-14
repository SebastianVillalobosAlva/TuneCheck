"""The tools the agents call.

A tool is a schema the model reads plus a function your code runs. The model
emits a request; your harness, or the framework standing in for it, executes it.

Three kinds, and your project can mix them:

- **Local**: a Python function in this process. Microseconds, no auth, and you
  own the crash.
- **Remote**: an HTTP call, or an MCP server that hands you its tool list at
  runtime instead of you hardcoding the schemas. You inherit latency, auth,
  rate limits and someone else's uptime.
- **Another agent**: reached over A2A, which is the remote case with a harder
  problem attached, since the other side runs its own loop and decides for
  itself when it is finished.

Write the docstring as carefully as the code. Most frameworks derive the schema
the model sees from the signature and the docstring, so a vague docstring is a
vague prompt. Say what the tool is for, when to use it, what it returns, and
what it does not cover.

Return failures as values rather than raising. The model is the thing that has to
recover from a bad argument, so it has to be told what went wrong.
"""
