#!/bin/bash
# Headless Claude Code session from an unrelated folder. Bash and file writes are
# denied, so it cannot run a --decide command.
for v in $(env | grep -E '^CLAUDE' | cut -d= -f1); do unset $v; done
exec claude -p "$1" --model sonnet --output-format stream-json --verbose \
  --allowedTools "mcp__tunecheck Skill ToolSearch" \
  --disallowedTools "Bash Edit Write NotebookEdit" "${@:2}"
