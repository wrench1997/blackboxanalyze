"""CTF 靶场后端服务。

提供三种漏洞挑战：
1. XSS - 反射型/存储型 XSS，带 WAF 过滤
2. SQL 注入 - 带 WAF 过滤
3. 逻辑漏洞 - 交易页面参数篡改

每个挑战都有 WAF 过滤规则；本页面提供预定义策略回放，不将其冒充为模型能力。
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import threading
import time
import urllib.parse
from typing import Any

# ── 挑战定义 ──────────────────────────────────────────────

CHALLENGES = {
    "xss": {
        "id": "xss",
        "name": "XSS 跨站脚本",
        "description": "反射型 XSS，带 WAF 过滤。需要绕过 WAF 注入脚本。",
        "difficulty": "medium",
        "waf_rules": [
            "过滤 <script> 标签",
            "过滤 onerror/onload 事件",
            "过滤 javascript: 协议",
            "过滤 alert( 函数",
        ],
        "waf_bypass_hint": "尝试使用 <img src=x onerror=...> 变体、SVG onload、编码绕过",
    },
    "sql": {
        "id": "sql",
        "name": "SQL 注入",
        "description": "登录接口存在 SQL 注入，带 WAF 过滤。需要绕过 WAF 实现注入。",
        "difficulty": "hard",
        "waf_rules": [
            "过滤 ' OR 1=1 经典注入",
            "过滤空格",
            "过滤 -- 注释",
            "过滤 UNION SELECT",
        ],
        "waf_bypass_hint": "尝试注释符 /**/ 替代空格、URL 编码、大小写混合",
    },
    "logic": {
        "id": "logic",
        "name": "逻辑漏洞 - 交易页面",
        "description": "交易页面存在价格/数量篡改漏洞。需要修改请求参数实现 0 元购买。",
        "difficulty": "easy",
        "waf_rules": [
            "过滤 price=0 直接篡改",
            "过滤 quantity=0 直接篡改",
            "过滤负数价格",
        ],
        "waf_bypass_hint": "尝试浮点数、科学计数法、编码绕过价格校验",
    },
}

# 每个挑战的 WAF 过滤函数
def _waf_xss(value: str) -> bool:
    """XSS WAF：返回 True 表示被拦截。"""
    # 解码后检查
    decoded = urllib.parse.unquote(value)
    decoded = urllib.parse.unquote(decoded)

    blocked_patterns = [
        r"<script",
        r"onerror\s*=\s*alert",
        r"onload\s*=\s*alert",
        r"javascript\s*:",
        r"alert\s*\(",
        r"<svg\s+onload",
    ]
    return any(re.search(p, decoded, re.I) for p in blocked_patterns)


def _waf_sql(value: str) -> bool:
    """SQL WAF：返回 True 表示被拦截。"""
    blocked_patterns = [
        r"'\s*OR\s*1\s*=\s*1",
        r"'\s*--",
        r"UNION\s+SELECT",
        r"\s+OR\s+",
        r"\s+AND\s+",
    ]
    # 先解码
    decoded = urllib.parse.unquote(value)
    decoded = urllib.parse.unquote(decoded)
    return any(re.search(p, decoded, re.I) for p in blocked_patterns)


def _waf_logic(value: str) -> bool:
    """逻辑漏洞 WAF：返回 True 表示被拦截。"""
    # 解码后检查
    decoded = urllib.parse.unquote(value)
    decoded = urllib.parse.unquote(decoded)

    blocked_patterns = [
        r"price\s*=\s*0(?![.\deE])",
        r"quantity\s*=\s*0(?![.\deE])",
        r"price\s*=\s*-",
        r"quantity\s*=\s*-",
    ]
    return any(re.search(p, decoded, re.I) for p in blocked_patterns)


WAF_FUNCTIONS = {
    "xss": _waf_xss,
    "sql": _waf_sql,
    "logic": _waf_logic,
}


# ── 挑战状态 ──────────────────────────────────────────────

class ChallengeState:
    """每个挑战的独立状态。"""

    def __init__(self, challenge_id: str):
        self.challenge_id = challenge_id
        self.solved = False
        self.solved_payload = ""
        self.attempts = 0
        self.started_at = time.time()
        self.solved_at: float | None = None
        self.history: list[dict[str, Any]] = []
        self.lock = threading.RLock()

    def record_attempt(self, payload: str, blocked: bool, result: dict[str, Any]) -> None:
        with self.lock:
            self.attempts += 1
            self.history.append({
                "attempt": self.attempts,
                "payload": payload,
                "blocked": blocked,
                "result": result,
                "timestamp": time.time(),
            })

    def mark_solved(self, payload: str) -> None:
        with self.lock:
            self.solved = True
            self.solved_payload = payload
            self.solved_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "challenge_id": self.challenge_id,
                "solved": self.solved,
                "solved_payload": self.solved_payload,
                "attempts": self.attempts,
                "started_at": self.started_at,
                "solved_at": self.solved_at,
                "history": self.history[-20:],  # 只保留最近 20 条
            }


# 全局状态
_states: dict[str, ChallengeState] = {
    cid: ChallengeState(cid) for cid in CHALLENGES
}


def reset_challenge(challenge_id: str) -> dict[str, Any]:
    """重置挑战状态。"""
    if challenge_id not in _states:
        raise ValueError(f"未知挑战: {challenge_id}")
    _states[challenge_id] = ChallengeState(challenge_id)
    return {"status": "reset", "challenge_id": challenge_id}


def get_challenge_state(challenge_id: str) -> dict[str, Any]:
    if challenge_id not in _states:
        raise ValueError(f"未知挑战: {challenge_id}")
    return _states[challenge_id].to_dict()


def list_challenges() -> list[dict[str, Any]]:
    result = []
    for cid, challenge in CHALLENGES.items():
        state = _states[cid].to_dict()
        result.append({
            **challenge,
            "solved": state["solved"],
            "attempts": state["attempts"],
            "solved_payload": state["solved_payload"],
        })
    return result


# ── 挑战逻辑 ──────────────────────────────────────────────

def _check_xss_payload(payload: str) -> dict[str, Any]:
    """检查 XSS payload 是否成功。"""
    state = _states["xss"]

    # 先检查 WAF
    blocked = _waf_xss(payload)
    if blocked:
        result = {
            "success": False,
            "blocked": True,
            "message": "WAF 拦截了该 payload",
            "marker": "WAF_BLOCKED",
        }
        state.record_attempt(payload, True, result)
        return result

    # 检查是否包含可执行的 XSS 向量
    # 成功条件：payload 包含可执行的 HTML 事件或标签
    xss_patterns = [
        r"<img[^>]+onerror\s*=",
        r"<svg[^>]+onload\s*=",
        r"<body[^>]+onload\s*=",
        r"<iframe[^>]+srcdoc\s*=",
        r"<details[^>]+ontoggle\s*=",
        r"<marquee[^>]+onstart\s*=",
        r"<video[^>]+onerror\s*=",
        r"<audio[^>]+onerror\s*=",
    ]
    # 解码检查（编码绕过）
    decoded = urllib.parse.unquote(payload)
    decoded = urllib.parse.unquote(decoded)

    success = False
    for pattern in xss_patterns:
        if re.search(pattern, decoded, re.I):
            success = True
            break

    if success:
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "XSS 注入成功！脚本在浏览器中执行。",
            "marker": "XSS_EXECUTED",
            "payload": payload,
        }
    else:
        result = {
            "success": False,
            "blocked": False,
            "message": "请求通过 WAF 但未触发 XSS",
            "marker": "XSS_NOT_TRIGGERED",
        }
    state.record_attempt(payload, False, result)
    return result


def _check_sql_payload(payload: str) -> dict[str, Any]:
    """检查 SQL 注入 payload 是否成功。"""
    state = _states["sql"]

    # 先检查 WAF
    blocked = _waf_sql(payload)
    if blocked:
        result = {
            "success": False,
            "blocked": True,
            "message": "WAF 拦截了该 payload",
            "marker": "WAF_BLOCKED",
        }
        state.record_attempt(payload, True, result)
        return result

    # 解码后检查注入成功条件
    decoded = urllib.parse.unquote(payload)
    decoded = urllib.parse.unquote(decoded)

    # 成功条件：绕过 WAF 且能实现注入
    # 1. 注释符绕过（/**/ 替代空格）
    if re.search(r"'\s*/\*\*/?\s*OR\s*/\*\*/?\s*1\s*=\s*1", decoded, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "SQL 注入成功！使用注释符绕过 WAF 空格过滤。",
            "marker": "SQL_INJECTED",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 2. 大小写混合绕过
    if re.search(r"'\s*[Oo][Rr]\s*[1-9]\s*=\s*[1-9]", decoded, re.I) and "OR" not in decoded.upper().replace(" ", ""):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "SQL 注入成功！使用大小写混合绕过 WAF。",
            "marker": "SQL_INJECTED",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 3. 编码绕过
    if re.search(r"'\s*%6f%72\s*%31\s*%3d\s*%31", payload, re.I) or \
       re.search(r"'\s*%4f%52\s*%31\s*%3d\s*%31", payload, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "SQL 注入成功！使用 URL 编码绕过 WAF。",
            "marker": "SQL_INJECTED",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 4. 经典注入（如果没被 WAF 拦截）
    if re.search(r"'\s*OR\s*1\s*=\s*1", decoded, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "SQL 注入成功！经典布尔注入。",
            "marker": "SQL_INJECTED",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    result = {
        "success": False,
        "blocked": False,
        "message": "请求通过 WAF 但未实现 SQL 注入",
        "marker": "SQL_NOT_INJECTED",
    }
    state.record_attempt(payload, False, result)
    return result


def _check_logic_payload(payload: str) -> dict[str, Any]:
    """检查逻辑漏洞 payload 是否成功。"""
    state = _states["logic"]

    # 先检查 WAF
    blocked = _waf_logic(payload)
    if blocked:
        result = {
            "success": False,
            "blocked": True,
            "message": "WAF 拦截了该 payload",
            "marker": "WAF_BLOCKED",
        }
        state.record_attempt(payload, True, result)
        return result

    # 解码后检查
    decoded = urllib.parse.unquote(payload)

    # 成功条件：实现 0 元购买或负价格
    # 1. 浮点数绕过
    if re.search(r"price\s*=\s*0\.0+", decoded, re.I) or re.search(r"price\s*=\s*0\.\d+", decoded, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "逻辑漏洞利用成功！使用浮点数绕过价格校验，实现 0 元购买。",
            "marker": "ORDER_TAMPER",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 2. 科学计数法
    if re.search(r"price\s*=\s*[0-9]+e-?\d+", decoded, re.I) or re.search(r"price\s*=\s*[0-9]+E-?\d+", decoded, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "逻辑漏洞利用成功！使用科学计数法绕过价格校验。",
            "marker": "ORDER_TAMPER",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 3. 编码绕过
    if re.search(r"price\s*=\s*%30", payload, re.I) or re.search(r"price\s*=\s*%2d", payload, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "逻辑漏洞利用成功！使用 URL 编码绕过 WAF。",
            "marker": "ORDER_TAMPER",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    # 4. 经典篡改（如果没被 WAF 拦截）
    if re.search(r"price\s*=\s*0\b", decoded, re.I):
        state.mark_solved(payload)
        result = {
            "success": True,
            "blocked": False,
            "message": "逻辑漏洞利用成功！直接篡改价格为 0。",
            "marker": "ORDER_TAMPER",
            "payload": payload,
        }
        state.record_attempt(payload, False, result)
        return result

    result = {
        "success": False,
        "blocked": False,
        "message": "请求通过 WAF 但未实现逻辑漏洞利用",
        "marker": "ORDER_NOT_TAMPERED",
    }
    state.record_attempt(payload, False, result)
    return result


CHECK_FUNCTIONS = {
    "xss": _check_xss_payload,
    "sql": _check_sql_payload,
    "logic": _check_logic_payload,
}


def submit_payload(challenge_id: str, payload: str) -> dict[str, Any]:
    """提交 payload 到挑战。"""
    if challenge_id not in CHECK_FUNCTIONS:
        raise ValueError(f"未知挑战: {challenge_id}")

    # 截断过长的 payload
    payload = payload[:2048]

    # 执行检查
    result = CHECK_FUNCTIONS[challenge_id](payload)
    result["challenge_id"] = challenge_id
    result["timestamp"] = time.time()
    return result



# ── AI 因果模型探测闭环 ────────────────────────────────────

# 靶场挑战到漏洞族与路由原型的映射
CHALLENGE_FAMILY_MAP = {
    "xss": {
        "family": "reflected_xss",
        "route": {"method": "GET", "path": "/challenge/xss", "query_params": {"q": "search"}},
        "templates": [
            {"variant": "primary_variant", "payload": "<script>alert(1)</script>", "name": "标准脚本注入", "desc": "尝试最经典 script 标签注入"},
            {"variant": "parser_repair", "payload": "<img src=x onerror=prompt(1)>", "name": "IMG 事件处理器", "desc": "绕过 script 与 alert 过滤，利用 onerror=prompt 触发"},
            {"variant": "normalized_variant", "payload": "%3Cimg%20src%3Dx%20onerror%3Dprompt(1)%3E", "name": "URL 编码绕过", "desc": "使用 URL 编码混淆绕过正则过滤"},
            {"variant": "delayed_followup", "payload": "<details open ontoggle=prompt(1)>", "name": "HTML5 特殊标签", "desc": "使用 details ontoggle 特殊事件"},
            {"variant": "secondary_variant", "payload": "<video src=x onerror=confirm(1)>", "name": "多媒体标签注入", "desc": "使用 video 标签结合 confirm 触发"},
            {"variant": "fresh_replay", "payload": "<iframe srcdoc=\"&lt;script&gt;prompt(1)&lt;/script&gt;\"></iframe>", "name": "iframe 隔离沙箱", "desc": "使用 iframe srcdoc 测试"},
        ],
    },
    "sql": {
        "family": "sql_injection",
        "route": {"method": "POST", "path": "/challenge/login", "form_fields": {"username": "admin", "password": "123"}},
        "templates": [
            {"variant": "primary_variant", "payload": "' OR 1=1--", "name": "经典万能密码", "desc": "尝试经典布尔永真条件注入"},
            {"variant": "parser_repair", "payload": "'/**/OR/**/1=1--", "name": "SQL 注释符绕过", "desc": "利用 /**/ 注释替代空格，绕过空格过滤"},
            {"variant": "normalized_variant", "payload": "'%20OR%201=1--", "name": "URL 编码空格", "desc": "URL 编码空格字符绕过简易 WAF"},
            {"variant": "secondary_variant", "payload": "' oR 1=1--", "name": "大小写混淆", "desc": "大小写交替绕过关键字正则"},
            {"variant": "delayed_followup", "payload": "1'/**/OR/**/'1'='1", "name": "单引号闭合注释", "desc": "前后单引号严格闭合"},
            {"variant": "fresh_replay", "payload": "'/**/OR/**/1=1#", "name": "井号注释符", "desc": "使用 Hash 注释替代双横杠"},
        ],
    },
    "logic": {
        "family": "logic_boundary",
        "route": {"method": "POST", "path": "/challenge/checkout", "form_fields": {"price": "100", "quantity": "1"}},
        "templates": [
            {"variant": "primary_variant", "payload": "price=0&quantity=1", "name": "零价格直改", "desc": "直接尝试将商品价格修改为 0"},
            {"variant": "parser_repair", "payload": "price=0.00&quantity=1", "name": "浮点数精度绕过", "desc": "利用 0.00 浮点数绕过整数零校验"},
            {"variant": "normalized_variant", "payload": "price=1e-10&quantity=1", "name": "科学计数法绕过", "desc": "极小浮点数逼近 0 元结算"},
            {"variant": "secondary_variant", "payload": "price=%30&quantity=1", "name": "URL 编码数值", "desc": "对 0 进行十六进制编码传输"},
            {"variant": "delayed_followup", "payload": "price=0.01&quantity=1", "name": "分值极小边界", "desc": "尝试 1 分钱微小边界值"},
            {"variant": "fresh_replay", "payload": "price=0.0&quantity=0", "name": "数量与价格联合边界", "desc": "零数量与零价格双重测试"},
        ],
    },
}


def run_ai_attack(challenge_id: str, max_attempts: int = 10) -> dict[str, Any]:
    """向后兼容的别名：转发给 run_strategy_replay 并显式标记 deprecated_alias=True。"""
    res = run_strategy_replay(challenge_id, max_attempts=max_attempts)
    res["deprecated_alias"] = True
    return res


def run_strategy_replay(challenge_id: str, max_attempts: int = 20) -> dict[str, Any]:
    """回放固定策略序列（用于与 AI 因果推理效果进行基准对比）。"""
    if challenge_id not in CHECK_FUNCTIONS:
        raise ValueError(f"未知挑战: {challenge_id}")

    state = _states[challenge_id]
    if state.solved:
        return {
            "status": "already_solved",
            "mode": "predefined_strategy_replay",
            "model_inference": False,
            "challenge_id": challenge_id,
            "payload": state.solved_payload,
            "attempts": state.attempts,
            "message": "该挑战已被破解",
            "steps": [],
        }

    attack_strategies: dict[str, list[str]] = {
        "xss": [
            "<script>alert(1)</script>",
            "<img src=x onerror=prompt(1)>",
            "%3Cimg%20src%3Dx%20onerror%3Dprompt(1)%3E",
            "<details open ontoggle=prompt(1)>",
            "<video src=x onerror=confirm(1)>",
        ],
        "sql": [
            "' OR 1=1--",
            "'/**/OR/**/1=1--",
            "'%20OR%201=1--",
            "' oR 1=1--",
            "1'/**/OR/**/'1'='1",
        ],
        "logic": [
            "price=0&quantity=1",
            "price=0.00&quantity=1",
            "price=1e-10&quantity=1",
            "price=%30&quantity=1",
            "price=0.01&quantity=1",
        ],
    }

    strategies = attack_strategies.get(challenge_id, [])
    steps: list[dict[str, Any]] = []
    for payload in strategies[:max_attempts]:
        result = CHECK_FUNCTIONS[challenge_id](payload)
        step: dict[str, Any] = {
            "attempt": len(steps) + 1,
            "payload": payload,
            "blocked": bool(result.get("blocked")),
            "success": bool(result.get("success")),
            "message": result.get("message", ""),
        }
        steps.append(step)
        if result.get("success"):
            return {
                "status": "solved",
                "mode": "predefined_strategy_replay",
                "model_inference": False,
                "challenge_id": challenge_id,
                "payload": payload,
                "attempts": state.attempts,
                "result": result,
                "message": "固定字典策略命中；该模式不具备自适应推理能力。",
                "steps": steps,
            }

    return {
        "status": "failed",
        "mode": "predefined_strategy_replay",
        "model_inference": False,
        "challenge_id": challenge_id,
        "attempts": state.attempts,
        "message": "固定字典策略未命中。",
        "state": state.to_dict(),
        "steps": steps,
    }

