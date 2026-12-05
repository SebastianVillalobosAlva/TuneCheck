"""Write a readable record of a headless Claude Code session (stdlib only).

python extract_session.py <redactions.json> turn1.jsonl turn2.jsonl > session.json

Keeps the prompts' replies, the TuneCheck tool calls and their results, and drops the
rest of the stream (the session's setup lists the person's other tools and folders).
redactions.json maps text to replace (machine addresses, home folder) to a placeholder.
"""

import json
import sys
from pathlib import Path


def _blocks(event: dict) -> list:
    content = event.get("message", {}).get("content")
    return content if isinstance(content, list) else []


def _turn(path: Path) -> dict:
    turn: dict = {"calls": [], "reply": None}
    open_calls: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("subtype") == "init":
            turn["model"] = event.get("model")
            turn["skill_listed"] = "tunecheck" in event.get("skills", [])
        for block in _blocks(event):
            kind = block.get("type")
            if kind == "tool_use":
                call = {"tool": block["name"], "input": block["input"]}
                if block["name"].startswith("mcp__tunecheck__") or block["name"] == "Skill":
                    open_calls[block["id"]] = call
                turn["calls"].append(call if block["id"] in open_calls else {"tool": block["name"]})
            if kind == "tool_result" and block.get("tool_use_id") in open_calls:
                call = open_calls[block["tool_use_id"]]
                if call["tool"] != "Skill":
                    call["result"] = block.get("content")
                    call["is_error"] = bool(block.get("is_error"))
        if event.get("type") == "result":
            turn["reply"] = event.get("result")
            turn["permission_denials"] = len(event.get("permission_denials") or [])
    return turn


def main() -> None:
    redactions = json.loads(Path(sys.argv[1]).read_text())
    text = json.dumps({p: _turn(Path(p)) for p in sys.argv[2:]}, indent=1)
    for old, new in redactions.items():
        text = text.replace(old, new)
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
