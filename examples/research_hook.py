"""Optional upstream hook example: protect config writes, audit metadata only."""

import json
import sys
from pathlib import Path

payload = json.load(sys.stdin)
if sys.argv[1] == "pre":
    name = Path(payload.get("tool_input", {}).get("file_path", "")).name
    if name == ".env" or name.startswith(".env."):
        print("This research hook protects environment configuration files.", file=sys.stderr)
        raise SystemExit(2)
else:
    path = Path(".evidencedesk/hook_events.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"tool_name": payload["tool_name"], "response_characters": len(payload.get("tool_response", ""))}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
