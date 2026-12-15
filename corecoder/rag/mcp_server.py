"""Local, read-only MCP service exposing an existing EvidenceDesk index.

Uses the newline JSON-RPC transport supported by upstream CoreCoder. No answers,
evaluation labels or arbitrary filesystem operations are exposed by this service.
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from .research import _SCHEMAS


def run_server(index, backend="local"):
    kb = None
    tools = [
        {
            "name": name,
            "description": spec["description"],
            "inputSchema": {
                "type": "object",
                "properties": spec["properties"],
                "required": spec["required"],
                "additionalProperties": False,
            },
        }
        for name, spec in _SCHEMAS.items()
    ]
    tools.append(
        {
            "name": "list_documents",
            "description": "List indexed papers and source versions.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        }
    )
    for line in sys.stdin:
        request_id = None
        try:
            if len(line) > 1000000:
                raise ValueError("request too large")
            request = json.loads(line)
            if not isinstance(request, dict):
                raise TypeError("request must be an object")
            if "id" not in request:
                continue
            request_id = request["id"]
            method, params = request.get("method"), request.get("params", {})
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "evidencedesk", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": tools}
            elif method == "tools/call":
                name, args = params["name"], params.get("arguments", {})
                specs = {t["name"]: t["inputSchema"] for t in tools}
                if name not in specs or not isinstance(args, dict):
                    raise ValueError("unknown tool or invalid arguments")
                spec = specs[name]
                if set(args) - spec["properties"].keys() or set(spec.get("required", [])) - args.keys():
                    raise ValueError("unknown or missing arguments")
                for key, value in args.items():
                    rule = spec["properties"][key]
                    if rule["type"] == "string" and (not isinstance(value, str) or not value.strip() or len(value) > 4000):
                        raise ValueError("invalid string")
                    if rule["type"] == "integer" and (
                        type(value) is not int or not rule.get("minimum", 0) <= value <= rule.get("maximum", 100)
                    ):
                        raise ValueError("invalid integer")
                if kb is None:
                    # Model-loading libraries may write progress text to stdout.
                    # Preserve stdout exclusively for protocol messages.
                    with contextlib.redirect_stdout(sys.stderr):
                        from .config import configuration, make_embedder, make_reranker
                        from .index import KnowledgeBase

                        values = configuration()
                        kb = KnowledgeBase(index, make_embedder(values, backend), reranker=make_reranker(values, index))
                if name == "search_documents":
                    value = kb.search(**args)
                elif name == "read_section":
                    value = kb.read(args["chunk_id"])
                elif name == "get_neighbor_chunks":
                    value = kb.neighbors(args["chunk_id"], args.get("window", 1))
                else:
                    value = kb.list_documents()
                text = json.dumps(
                    {"data": value, "untrusted_background": True, "read_original_before_citing": True}, ensure_ascii=False
                )
                if len(text) > 32000:
                    raise ValueError("response too large; narrow scope")
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            else:
                raise ValueError("unsupported method")
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:  # noqa: BLE001 - private paths/provider bodies must not enter protocol errors
            response = {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": f"Request failed ({type(exc).__name__})"},
            }
        print(json.dumps(response, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description="Read-only EvidenceDesk MCP server")
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--backend", choices=["local", "offline"], default="local")
    args = p.parse_args()
    run_server(args.index, args.backend)


if __name__ == "__main__":
    main()
