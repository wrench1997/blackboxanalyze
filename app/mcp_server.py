"""Model Context Protocol (MCP) Server for BlackBoxAnalyze Deep Verification Engine.

Exposes the local CPG, Taint, MCTS, and Evasion engines as standard MCP tools
over JSON-RPC 2.0 (Stdio transport). Compatible with Cursor, Claude Desktop,
Antigravity, and any custom MCP Client.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional

from app.agent_bridge import DomainAIToolDispatcher, OPENAI_TOOL_DEFINITIONS

logger = logging.getLogger(__name__)

SERVER_NAME = "blackboxanalyze-deep-verifier"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"


# ── MCP Tool Schema Adapter ──────────────────────────────────────────────────

def get_mcp_tools() -> List[Dict[str, Any]]:
    """Converts internal tool definitions to standard Model Context Protocol (MCP) Tool schemas."""
    mcp_tools = []
    for tool_def in OPENAI_TOOL_DEFINITIONS:
        fn = tool_def["function"]
        mcp_tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "inputSchema": fn["parameters"],
        })
    return mcp_tools


# ── MCP JSON-RPC Request Processor ───────────────────────────────────────────

class MCPServerHandler:
    """Processes incoming JSON-RPC 2.0 MCP requests and produces standard responses."""

    def __init__(self) -> None:
        self.initialized = False

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handles a single JSON-RPC message dictionary."""
        msg_id = message.get("id")
        method = message.get("method")
        params = message.get("params", {})

        # Handle notifications (no id)
        if msg_id is None:
            if method == "notifications/initialized":
                self.initialized = True
            return None

        # 1. initialize
        if method == "initialize":
            self.initialized = True
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {
                            "listChanged": False,
                        },
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        # 2. ping
        elif method == "ping":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {},
            }

        # 3. tools/list
        elif method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "tools": get_mcp_tools(),
                },
            }

        # 4. tools/call
        elif method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})

            result = DomainAIToolDispatcher.execute_tool(tool_name, arguments)
            is_error = result.get("status") == "error"

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": is_error,
                },
            }

        # Unknown method
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32601,
                    "message": f"Method not found: '{method}'",
                },
            }


# ── Stdio Transport Loop ──────────────────────────────────────────────────────

def run_stdio_server() -> None:
    """Runs the MCP JSON-RPC server listening on stdin and writing to stdout."""
    handler = MCPServerHandler()
    logger.info(f"Starting {SERVER_NAME} v{SERVER_VERSION} MCP Stdio Server...")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handler.handle_message(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            logger.exception(f"Unexpected error in MCP stdio loop: {exc}")


if __name__ == "__main__":
    run_stdio_server()
