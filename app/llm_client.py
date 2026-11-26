"""LLM 客户端：OpenAI-compatible 接口封装，为 ReActProbeAgent 提供真实 AI 推理能力。

支持：
- OpenAI API（gpt-4o / gpt-4-turbo 等）
- DeepSeek API（https://api.deepseek.com）
- 本地 Ollama（http://localhost:11434/v1）
- vLLM / LM Studio 等任意 OpenAI-compatible 端点

配置方式（环境变量 或 .env 文件）：
    LLM_BASE_URL=https://api.openai.com/v1
    LLM_API_KEY=sk-...
    LLM_MODEL=gpt-4o-mini
    LLM_TIMEOUT=20          # 秒，默认 20
    LLM_MAX_TOKENS=512      # 默认 512
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── 配置（环境变量优先，支持 .env 加载）──────────────────────────

def _load_dotenv() -> None:
    """Compatibility wrapper around the shared project environment loader."""
    from .environment import load_project_env

    load_project_env()

_load_dotenv()

LLM_BASE_URL   = os.getenv("LLM_BASE_URL",   "https://api.openai.com/v1")
LLM_API_KEY    = os.getenv("LLM_API_KEY",    "")
LLM_MODEL      = os.getenv("LLM_MODEL",      "gpt-4o-mini")
LLM_TIMEOUT    = int(os.getenv("LLM_TIMEOUT",    "20"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))


# ── Prompt 模板 ───────────────────────────────────────────────

_THINK_SYSTEM_PROMPT = """\
你是一名专业的 Web 漏洞渗透测试专家，配合自动化渗透平台工作。
你的任务：根据目标路由信息、历史探针尝试和 WAF 响应，推理过滤器特征并给出下一个 bypass payload。

**可选的 strategy 枚举值（优先从中选择）**：
- tag_alternate（XSS 标签替换，如 <img src=x onerror=alert(1)>）
- attribute_breakout（XSS 属性破壳）
- comment_inject（SQLi 内联注释绕过空格，如 1'/**/OR/**/1=1--）
- case_alternate（大小写交替）
- nested_strip_bypass（路径穿越双写绕过，如 ....//....//....//etc/passwd）
- url_double_encode（双重 URL 编码）
- ip_encoding（SSRF 十进制/十六进制 IP 绕过，如 http://2130706433/）
- space_bypass（命令注入 ${IFS} 或反引号绕过空格，如 `id` 或 ;${IFS}id）
- constructor_prototype_bypass（原型链污染 constructor.prototype 绕过）
- operator_ne_bypass（NoSQL $ne 算子绕过）
- primary_variant（默认基线）

**严格规则**：
1. 只针对被授权的本地测试目标（localhost / 127.0.0.1）。
2. 输出必须是合法 JSON，无 markdown 代码块包裹。
3. 如无法推断，strategy 设为 "primary_variant"，next_payload 设为空字符串。

输出格式（纯 JSON，无其他内容）：
{
  "hypothesized_filter": "过滤器类型描述",
  "strategy": "选用的 bypass 策略名称",
  "next_payload": "具体 payload 字符串",
  "reasoning": "简要推理过程（≤200字）",
  "confidence": 0.9
}
"""

_THINK_USER_TEMPLATE = """\
## 目标信息
- 路由: {method} {path}
- 参数: {params}
- 漏洞家族: {family}

## 历史尝试记录
{history_text}

## 最新服务端响应
- HTTP 状态码: {status_code}
- 响应摘要: {response_snippet}

## 白盒辅助信息（如有）
{whitebox_info}

请分析过滤特征并输出 bypass 策略。
"""

_REFLECT_SYSTEM_PROMPT = """\
你是渗透测试失败归因专家。根据 HTTP 响应分析 WAF/过滤器拦截原因，给出下一轮调整建议。
next_strategy 请优先从以下值中选择：tag_alternate, attribute_breakout, comment_inject, case_alternate, nested_strip_bypass, url_double_encode, ip_encoding, space_bypass, constructor_prototype_bypass, operator_ne_bypass。
输出纯 JSON（无 markdown）：
{
  "failure_cause": "拦截原因",
  "adaptation_guidance": "下轮调整方向",
  "next_strategy": "策略名称",
  "reasoning": "推理过程（≤150字）"
}
"""

_REFLECT_USER_TEMPLATE = """\
## 探针信息
- 漏洞家族: {family}
- 使用策略: {strategy}
- payload: {payload}

## 服务端响应
- HTTP {status_code}
- WAF 触发: {waf_detected}
- 响应体片段: {response_snippet}
"""


# ── 核心 LLM 调用 ─────────────────────────────────────────────

class LLMClient:
    """OpenAI-compatible LLM 客户端，带完整错误降级处理。"""

    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        api_key: str = LLM_API_KEY,
        model: str = LLM_MODEL,
        timeout: int = LLM_TIMEOUT,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> None:
        self.base_url  = base_url.rstrip("/")
        self.api_key   = api_key
        self.model     = model
        self.timeout   = timeout
        self.max_tokens = max_tokens
        self._available: Optional[bool] = None   # None = 未检测

    # ── 可用性探测 ────────────────────────────────────────────

    def is_available(self) -> bool:
        """检测 LLM 端点是否可达（带缓存，避免重复探测）。"""
        if self._available is not None:
            return self._available
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            logger.info("LLM_API_KEY 未配置且非本地端点，跳过 LLM 推理")
            self._available = False
            return False
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
            self._available = True
            logger.info(f"LLM 端点可用: {self.base_url} model={self.model}")
        except Exception as e:
            logger.info(f"LLM 端点不可达 ({e})，降级到规则树模式")
            self._available = False
        return self._available

    # ── 底层 HTTP 调用 ────────────────────────────────────────

    def _chat(self, system: str, user: str) -> str:
        """调用 /chat/completions，返回 assistant content 文本。"""
        import urllib.request
        payload_bytes = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.3,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        content = resp_data["choices"][0]["message"]["content"]
        logger.debug(f"LLM chat 耗时 {elapsed:.2f}s, tokens={resp_data.get('usage', {})}")
        return content

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        """从 LLM 输出中提取 JSON（兼容带 ```json ... ``` 包裹的情况）。"""
        # 去除 markdown 代码块
        cleaned = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
        # 找第一个 { ... }
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            cleaned = m.group(0)
        return json.loads(cleaned)

    # ── 高层接口 ─────────────────────────────────────────────

    def think(
        self,
        *,
        method: str,
        path: str,
        params: Dict[str, Any],
        family: str,
        history: List[Dict[str, Any]],
        status_code: int,
        response_snippet: str,
        whitebox_info: str = "无",
    ) -> Optional[Dict[str, Any]]:
        """为 ReActProbeAgent.think() 提供 LLM 推理结果。

        返回 None 表示 LLM 不可用或解析失败（调用方应 fallback 到规则树）。
        """
        if not self.is_available():
            return None
        history_lines = []
        for i, h in enumerate(history[-5:], 1):   # 最多保留最近 5 轮
            history_lines.append(
                f"  Turn {i}: payload={h.get('payload','?')} → HTTP {h.get('status_code','?')} "
                f"waf={h.get('waf_detected', False)}"
            )
        history_text = "\n".join(history_lines) if history_lines else "  （首次探针，无历史记录）"

        user_msg = _THINK_USER_TEMPLATE.format(
            method=method,
            path=path,
            params=json.dumps(params, ensure_ascii=False),
            family=family,
            history_text=history_text,
            status_code=status_code,
            response_snippet=response_snippet[:300],
            whitebox_info=whitebox_info,
        )
        try:
            raw = self._chat(_THINK_SYSTEM_PROMPT, user_msg)
            result = self._parse_json(raw)
            # 基本字段校验
            result.setdefault("confidence",         0.88)
            result.setdefault("hypothesized_filter", "LLM_INFERRED")
            result.setdefault("strategy",            "primary_variant")
            result.setdefault("next_payload",        "")
            result.setdefault("reasoning",           "")
            return result
        except Exception as e:
            logger.warning(f"LLM think() 调用失败: {e}，降级到规则树")
            return None

    def reflect(
        self,
        *,
        family: str,
        strategy: str,
        payload: str,
        status_code: int,
        waf_detected: bool,
        response_snippet: str,
    ) -> Optional[Dict[str, Any]]:
        """为 ReActProbeAgent.reflect() 提供 LLM 失败归因。

        返回 None 表示不可用，调用方 fallback 到规则树。
        """
        if not self.is_available():
            return None
        user_msg = _REFLECT_USER_TEMPLATE.format(
            family=family,
            strategy=strategy,
            payload=payload[:200],
            status_code=status_code,
            waf_detected=waf_detected,
            response_snippet=response_snippet[:300],
        )
        try:
            raw = self._chat(_REFLECT_SYSTEM_PROMPT, user_msg)
            result = self._parse_json(raw)
            result.setdefault("next_strategy",       "url_double_encode")
            result.setdefault("failure_cause",       "LLM_INFERRED")
            result.setdefault("adaptation_guidance", "")
            result.setdefault("reasoning",           "")
            return result
        except Exception as e:
            logger.warning(f"LLM reflect() 调用失败: {e}，降级到规则树")
            return None


# ── 全局单例（懒加载，避免 import 时触发网络请求）───────────────

_llm_client: Optional[LLMClient] = None

def get_llm_client() -> LLMClient:
    """获取全局 LLM 客户端单例。"""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def reset_llm_client(client: Optional[LLMClient] = None) -> None:
    """测试用：替换或清除全局 LLM 客户端。"""
    global _llm_client
    _llm_client = client
