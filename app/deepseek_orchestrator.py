"""DeepSeek General LLM Orchestrator for Dual-Brain Security Verification.

Connects to the GenVideos / DeepSeek OpenAI-compatible gateway (e.g. http://112.111.7.91:7980/v1),
delegates deep formal verification, Def-Use dataflow proofs, and MCTS AST patching
to the local domain AI engines (Tree-sitter UCPG, MCTS, AAR, Causal Mutator).
Supports both native API function calling and in-context ReAct tool calling.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.agent_bridge import (
    OPENAI_TOOL_DEFINITIONS,
    DomainAIToolDispatcher,
    format_tool_response_for_llm,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://112.111.7.91:7980/v1"
DEFAULT_MODEL = "DeepSeek-V4-Flash-0731"

SYSTEM_ORCHESTRATOR_PROMPT = """You are the Lead Security Architect and General AI Brain in a Dual-Brain Autonomous Security System.

Your Responsibilities:
1. Triage user requests, inspect code snippets, and identify potential high-risk security flaws or logical vulnerabilities.
2. Formulate security hypotheses, but DO NOT guess or hallucinate on complex dataflows, concurrency races, or encoding sequences.
3. WHENEVER mathematical certainty, Def-Use dataflow tracking, cross-file taint paths, or AST repair is required, invoke your specialized local AI tools:

Available Specialized AI Tools:
- `deep_cpg_symbolic_audit(source_code, language, file_path)`: Zero-hallucination Tree-sitter AST/CPG formal invariant verification on Go, Java, TypeScript, and Python code.
- `cross_file_taint_tracer(files, entry_point)`: Multi-file source-to-sink taint propagation and call-graph tracing.
- `mcts_ast_remediate(vulnerable_code, rule_id)`: Monte Carlo Tree Search AST auto-remediations verified by AAR formal checkers.
- `adaptive_probe_mutate(base_payload, vuln_family, observed_block_signal)`: Generates WAF-evading adversarial payloads.
- `query_experience_bank(vuln_family, failure_signature)`: Retrieves structured legacy strategy hints. Every result is unreviewed advisory only, has no finding/evidence authority, and is not learning data.

EXPERIENCE-HINT RULE:
Treat every `query_experience_bank` result as an unverified suggestion, never as evidence that a control was bypassed or a vulnerability exists. Do not repeat its claimed reward as a measured result. Base findings only on current task evidence and independent typed verification with matched controls; if that evidence is absent, say `not_evaluated` and ask for what is missing.

HOW TO CALL TOOLS:
When you need to invoke a tool, output a single markdown code block with the identifier `tool_call`:
```tool_call
{
  "name": "deep_cpg_symbolic_audit",
  "arguments": {
    "source_code": "...",
    "language": "go"
  }
}
```
You can write your initial reasoning before the tool call. The system will execute the tool locally on the specialized AI engine and return the formal proof observation in the next turn.

Once you receive the observation, synthesize the findings and provide your final security report and recommendations.
"""


class DeepSeekClient:
    """Lightweight HTTP client for OpenAI-compatible DeepSeek endpoints using standard urllib."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("GENVIDEOS_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.native_tools_supported = True

    def chat_completions(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Calls /v1/chat/completions with automatic fallback for non-native tool servers."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        # If native tools already known to be unsupported, don't pass tools in body
        use_tools = tools if (tools and self.native_tools_supported) else None

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if use_tools:
            payload["tools"] = use_tools
            payload["tool_choice"] = "auto"

        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=req_data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_bytes = resp.read()
                return json.loads(resp_bytes.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            # If server doesn't support --enable-auto-tool-choice, fallback to prompt mode
            if exc.code == 400 and ("auto-tool-choice" in err_body or "tool_choice" in err_body or "tools" in err_body):
                logger.info("Server does not support native tools parameter; switching to in-context tool calling.")
                self.native_tools_supported = False
                return self.chat_completions(messages=messages, tools=None, temperature=temperature)
            logger.error(f"DeepSeek HTTP error {exc.code}: {err_body}")
            raise RuntimeError(f"DeepSeek API Error [{exc.code}]: {err_body}") from exc
        except urllib.error.URLError as exc:
            logger.error(f"DeepSeek network connection error: {exc.reason}")
            raise RuntimeError(f"DeepSeek Network Error: {exc.reason}") from exc


class DeepSeekDualBrainOrchestrator:
    """Manages the full multi-turn interaction loop between DeepSeek and local Domain AI tools."""

    def __init__(
        self,
        client: Optional[DeepSeekClient] = None,
        max_tool_iterations: int = 5,
        custom_system_prompt: Optional[str] = None,
    ) -> None:
        self.client = client or DeepSeekClient()
        self.max_tool_iterations = max_tool_iterations
        self.system_prompt = custom_system_prompt or SYSTEM_ORCHESTRATOR_PROMPT
        self.conversation_history: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

    def reset_conversation(self) -> None:
        """Resets conversation history to initial system prompt."""
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]

    def _extract_in_context_tool_calls(self, text: str) -> List[Tuple[str, Dict[str, Any]]]:
        """Parses tool calls embedded in markdown code blocks like ```tool_call or ```json."""
        tool_calls: List[Tuple[str, Dict[str, Any]]] = []

        # 1. Pattern: ```tool_call ... ```
        tool_call_blocks = re.findall(r"```(?:tool_call|json)\s*([\s\S]*?)```", text, re.IGNORECASE)
        for block in tool_call_blocks:
            try:
                parsed = json.loads(block.strip())
                if isinstance(parsed, dict):
                    name = parsed.get("name") or parsed.get("tool") or parsed.get("function")
                    args = parsed.get("arguments") or parsed.get("args") or parsed.get("parameters") or {}
                    if name:
                        tool_calls.append((name, args if isinstance(args, dict) else {}))
            except Exception:
                pass

        return tool_calls

    def run_turn(
        self,
        user_input: str,
        mock_handler: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Executes a complete dual-brain turn:
        1. Adds user prompt to history.
        2. Sends to DeepSeek with tool schemas / prompt.
        3. Loops executing any requested tool_calls via DomainAIToolDispatcher.
        4. Terminates when DeepSeek provides final answer or hits max iterations.
        """
        self.conversation_history.append({"role": "user", "content": user_input})
        executed_tool_calls: List[Dict[str, Any]] = []

        for iteration in range(self.max_tool_iterations):
            # Call DeepSeek (or mock handler for testing)
            if mock_handler is not None:
                response = mock_handler(self.conversation_history)
            else:
                response = self.client.chat_completions(
                    messages=self.conversation_history,
                    tools=OPENAI_TOOL_DEFINITIONS,
                )

            choice = response["choices"][0]
            assistant_message = choice["message"]
            content = assistant_message.get("content", "") or ""
            self.conversation_history.append(assistant_message)

            native_tool_calls = assistant_message.get("tool_calls") or []
            in_context_tool_calls = self._extract_in_context_tool_calls(content)

            if not native_tool_calls and not in_context_tool_calls:
                # No more tools requested, DeepSeek provided final answer
                return {
                    "status": "completed",
                    "final_response": content,
                    "iterations_used": iteration + 1,
                    "executed_tool_calls": executed_tool_calls,
                }

            # A. Process native API tool calls
            if native_tool_calls:
                for tool_call in native_tool_calls:
                    call_id = tool_call.get("id", f"call_{len(executed_tool_calls)}")
                    func_info = tool_call.get("function", {})
                    tool_name = func_info.get("name", "")
                    args_raw = func_info.get("arguments", "{}")

                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                    except json.JSONDecodeError:
                        args = {}

                    tool_result = DomainAIToolDispatcher.execute_tool(tool_name, args)
                    executed_tool_calls.append({
                        "tool_name": tool_name,
                        "arguments": args,
                        "result": tool_result,
                    })

                    self.conversation_history.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": format_tool_response_for_llm(tool_name, tool_result),
                    })

            # B. Process in-context tool calls (for endpoints without native tool parsing)
            elif in_context_tool_calls:
                observations = []
                for tool_name, args in in_context_tool_calls:
                    tool_result = DomainAIToolDispatcher.execute_tool(tool_name, args)
                    executed_tool_calls.append({
                        "tool_name": tool_name,
                        "arguments": args,
                        "result": tool_result,
                    })
                    observations.append(
                        f"### Observation from tool `{tool_name}`:\n"
                        f"```json\n{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n```"
                    )

                obs_message = "\n\n".join(observations) + "\n\nPlease analyze this observation and provide the next step or your final report."
                self.conversation_history.append({"role": "user", "content": obs_message})

        return {
            "status": "max_iterations_reached",
            "final_response": self.conversation_history[-1].get("content", ""),
            "iterations_used": self.max_tool_iterations,
            "executed_tool_calls": executed_tool_calls,
        }


# ── Quick CLI Demonstration Runner ────────────────────────────────────────────

def run_cli_demo() -> None:
    """CLI runner to demo or interact with the DeepSeek Dual-Brain Orchestrator."""
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek Dual-Brain Security Orchestrator")
    parser.add_argument("--api-key", default=os.environ.get("GENVIDEOS_API_KEY", ""), help="GenVideos / DeepSeek API Key")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Gateway Base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model Name")
    parser.add_argument("--code-file", help="Path to code file to audit")
    args = parser.parse_args()

    client = DeepSeekClient(api_key=args.api_key, base_url=args.base_url, model=args.model)
    orchestrator = DeepSeekDualBrainOrchestrator(client=client)

    sample_code = """
package main

import (
    "database/sql"
    "errors"
)

// WithdrawBalance checks user balance and deducts amount without transaction lock
func WithdrawBalance(db *sql.DB, accID string, amount float64) error {
    var bal float64
    err := db.QueryRow("SELECT balance FROM accounts WHERE id = ?", accID).Scan(&bal)
    if err != nil {
        return err
    }
    if bal < amount {
        return errors.New("insufficient balance")
    }
    _, err = db.Exec("UPDATE accounts SET balance = balance - ? WHERE id = ?", amount, accID)
    return err
}
"""
    if args.code_file and os.path.exists(args.code_file):
        with open(args.code_file, "r", encoding="utf-8") as f:
            sample_code = f.read()

    prompt = f"请审查以下 Go 提现业务代码是否存在并发安全或逻辑漏洞，调用形式化验证工具证实，并给出修补方案：\n\n```go\n{sample_code}\n```"
    print("\n==================================================")
    print("🚀 发起双脑闭环调用 (DeepSeek + 本地 UCPG/MCTS 引擎)...")
    print("==================================================")
    try:
        res = orchestrator.run_turn(prompt)
        print("\n✅ 闭环执行完成！")
        print(f"执行轮次: {res['iterations_used']}")
        print(f"本地专用 AI 工具调用数: {len(res['executed_tool_calls'])}")
        for i, tc in enumerate(res['executed_tool_calls'], 1):
            print(f"  [{i}] 调用的工具: {tc['tool_name']}")
            print(f"      参数: {tc['arguments']}")
            print(f"      执行状态: {tc['result'].get('status')}")

        print("\n==================================================")
        print("📋 DeepSeek 通用大脑交付的最终安全分析报告:")
        print("==================================================")
        print(res["final_response"])
    except Exception as exc:
        print(f"\n[Error]: {exc}")


if __name__ == "__main__":
    run_cli_demo()
