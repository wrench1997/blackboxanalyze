"""Local JS/Python fixture runtimes for PG-429-HLLR.

Fixtures are benign business-logic defects (workflow transition and cache
identity). They run only from memory or a temporary local folder; no network,
browser, Docker, payload, or external target is involved.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.cpg_engine.invocation_witness import (
    InvocationFrame,
    InvocationWitness,
    frames_from_trace,
    source_hashes,
)


@dataclass(frozen=True)
class LogicFixtureCase:
    case_id: str
    language: str
    source_group: str
    category: str
    variant: str
    library_path: str
    app_path: str
    library_code: str
    app_code: str
    inputs: Tuple[Any, ...]
    root_marker: str
    call_marker: str
    library_function: str
    app_function: str = "handle"

    @property
    def files(self) -> Dict[str, str]:
        return {self.app_path: self.app_code, self.library_path: self.library_code}

    @property
    def dependency_files(self) -> set[str]:
        return {self.library_path}

    @property
    def expected_root_line(self) -> Optional[int]:
        if self.variant != "vulnerable_reachable":
            return None
        for index, line in enumerate(self.library_code.splitlines(), start=1):
            if self.root_marker in line:
                return index
        return None

    @property
    def expected_call_line(self) -> Optional[int]:
        if self.variant == "vulnerable_unreachable":
            return None
        for index, line in enumerate(self.app_code.splitlines(), start=1):
            if self.call_marker in line:
                return index
        return None


@dataclass(frozen=True)
class FixtureExecution:
    case: LogicFixtureCase
    witness: InvocationWitness
    typed_outcome: Mapping[str, Any]


def _js_trace_helper() -> str:
    return """function __pg429_record(role, functionName) {
  if (globalThis.__pg429_events) {
    globalThis.__pg429_events.push({role, function: functionName});
  }
}
"""


def _python_state_library(*, fixed: bool, function_name: str, safe_similar: bool = False) -> str:
    if safe_similar:
        return (
            f"def {function_name}(order, requested):\n"
            "    transitions = {\"draft\": (\"paid\",), \"paid\": (\"shipped\",)}\n"
            "    current = order.get(\"state\")\n"
            "    if requested not in transitions.get(current, ()):\n"
            "        raise ValueError(\"invalid_transition\")\n"
            "    updated = dict(order)\n"
            "    updated.update(state=requested)\n"
            "    return updated\n"
        )
    body = (
        "    allowed_next = {\"draft\": {\"paid\"}, \"paid\": {\"shipped\"}}\n"
        "    if requested not in allowed_next.get(order[\"state\"], set()):\n"
        "        raise ValueError(\"invalid_transition\")\n"
        "    order[\"state\"] = requested\n"
        if fixed else
        "    order[\"state\"] = requested\n"
    )
    return f"def {function_name}(order, requested):\n{body}    return order\n"


def _python_cache_library(*, fixed: bool, function_name: str, safe_similar: bool = False) -> str:
    key_line = (
        "cache_key = (user, record_key)"
        if safe_similar
        else ('cache_key = f"{user}:{record_key}"' if fixed else "cache_key = record_key")
    )
    return (
        "_CACHE = {}\n\n"
        f"def {function_name}(user, record_key):\n"
        f"    {key_line}\n"
        "    if cache_key in _CACHE:\n"
        "        return _CACHE[cache_key]\n"
        "    value = {\"owner\": user, \"key\": record_key}\n"
        "    _CACHE[cache_key] = value\n"
        "    return value\n"
    )


def _js_state_library(*, fixed: bool, function_name: str, safe_similar: bool = False) -> str:
    if safe_similar:
        return (
            _js_trace_helper()
            + f"function {function_name}(record, requested) {{\n"
            + f"  __pg429_record(\"library\", \"{function_name}\");\n"
            + "  const transitions = {draft: [\"paid\"], paid: [\"shipped\"]};\n"
            + "  const allowed = transitions[record.state] || [];\n"
            + "  if (!allowed.includes(requested)) throw new Error(\"invalid_transition\");\n"
            + "  return {...record, state: requested};\n"
            + "}\n"
            + f"module.exports = {{ {function_name} }};\n"
        )
    guard = (
        "  const allowedNext = {draft: new Set([\"paid\"]), paid: new Set([\"shipped\"])};\n"
        "  if (!allowedNext[record.state] || !allowedNext[record.state].has(requested)) {\n"
        "    throw new Error(\"invalid_transition\");\n"
        "  }\n"
        if fixed else ""
    )
    return (
        _js_trace_helper()
        + f"function {function_name}(record, requested) {{\n"
        + f"  __pg429_record(\"library\", \"{function_name}\");\n"
        + guard
        + "  record.state = requested;\n"
        + "  return record;\n}\n"
        + f"module.exports = {{ {function_name} }};\n"
    )


def _js_cache_library(*, fixed: bool, function_name: str, safe_similar: bool = False) -> str:
    key_line = (
        "const cacheKey = JSON.stringify([user, recordKey]);"
        if safe_similar
        else ("const cacheKey = `${user}:${recordKey}`;" if fixed else "const cacheKey = recordKey;")
    )
    return (
        _js_trace_helper()
        + "const cache = new Map();\n"
        + f"function {function_name}(user, recordKey) {{\n"
        + f"  __pg429_record(\"library\", \"{function_name}\");\n"
        + f"  {key_line}\n"
        + "  if (cache.has(cacheKey)) return cache.get(cacheKey);\n"
        + "  const value = {owner: user, key: recordKey};\n"
        + "  cache.set(cacheKey, value);\n"
        + "  return value;\n}\n"
        + f"module.exports = {{ {function_name} }};\n"
    )


def _python_app(*, category: str, reachable: bool, function_name: str) -> str:
    if category == "state_transition":
        args = "order, requested"
        call = f"    return {function_name}(order, requested)"
    else:
        args = "first_user, second_user"
        call = (
            f"    first = {function_name}(first_user, \"shared\")\n"
            f"    second = {function_name}(second_user, \"shared\")\n"
            "    return first, second"
        )
    if not reachable:
        call = "    return order if 'order' in locals() else {'state': 'unchanged'}" if category == "state_transition" else "    return [{'owner': first_user}, {'owner': second_user}]"
    return f"from pg429_lib import {function_name}\n\ndef handle({args}):\n{call}\n"


def _js_app(*, category: str, reachable: bool, function_name: str) -> str:
    if category == "state_transition":
        args = "record, requested"
        call = f"  return {function_name}(record, requested);"
    else:
        args = "firstUser, secondUser"
        call = (
            f"  const first = {function_name}(firstUser, \"shared\");\n"
            f"  const second = {function_name}(secondUser, \"shared\");\n"
            "  return [first, second];"
        )
    if not reachable:
        call = "  return record || {state: \"unchanged\"};" if category == "state_transition" else "  return [{owner: firstUser}, {owner: secondUser}];"
    return (
        f"const {{ {function_name} }} = require(\"./pg429_lib.js\");\n"
        + _js_trace_helper()
        + f"function handle({args}) {{\n"
        + "  __pg429_record(\"application\", \"handle\");\n"
        + call
        + "\n}\nmodule.exports = { handle };\n"
    )


def _build_case(
    *,
    language: str,
    source_group: str,
    category: str,
    variant: str,
    function_name: str,
    reachable: bool = True,
) -> LogicFixtureCase:
    fixed = variant in {"fixed_reachable", "safe_similar"}
    safe_similar = variant == "safe_similar"
    if language == "python":
        library_path = "pg429_lib.py"
        app_path = "pg429_app.py"
        if category == "state_transition":
            library_code = _python_state_library(fixed=fixed, function_name=function_name, safe_similar=safe_similar)
            inputs: Tuple[Any, ...] = ({"state": "cancelled", "id": "fixture"}, "shipped")
            root_marker = "order[\"state\"] = requested"
            call_marker = f"return {function_name}(order, requested)"
        else:
            library_code = _python_cache_library(fixed=fixed, function_name=function_name, safe_similar=safe_similar)
            inputs = ("alice", "bob")
            root_marker = "cache_key = f" if fixed else "cache_key = record_key"
            call_marker = f"first = {function_name}(first_user, \"shared\")"
        app_code = _python_app(category=category, reachable=reachable, function_name=function_name)
    else:
        library_path = "pg429_lib.js"
        app_path = "pg429_app.js"
        if category == "state_transition":
            library_code = _js_state_library(fixed=fixed, function_name=function_name, safe_similar=safe_similar)
            inputs = ({"state": "cancelled", "id": "fixture"}, "shipped")
            root_marker = "record.state = requested"
            call_marker = f"return {function_name}(record, requested)"
        else:
            library_code = _js_cache_library(fixed=fixed, function_name=function_name, safe_similar=safe_similar)
            inputs = ("alice", "bob")
            root_marker = "const cacheKey = `${user}:${recordKey}`" if fixed else "const cacheKey = recordKey"
            call_marker = f"const first = {function_name}(firstUser, \"shared\")"
        app_code = _js_app(category=category, reachable=reachable, function_name=function_name)
    return LogicFixtureCase(
        case_id=f"{source_group}-{language}-{category}-{variant}",
        language=language,
        source_group=source_group,
        category=category,
        variant=variant,
        library_path=library_path,
        app_path=app_path,
        library_code=library_code,
        app_code=app_code,
        inputs=inputs,
        root_marker=root_marker,
        call_marker=call_marker,
        library_function=function_name,
    )


def make_fixture_cases(split: str) -> List[LogicFixtureCase]:
    """Create disjoint train/holdout source groups with matched controls."""
    if split == "train":
        groups = (
            ("alpha_workflow", "state_transition", "transition"),
            ("beta_cache", "cache_identity", "fetch_profile"),
        )
    elif split == "holdout":
        groups = (
            ("gamma_lifecycle", "state_transition", "advance_record"),
            ("delta_memo", "cache_identity", "lookup_entry"),
        )
    else:
        raise ValueError(f"unknown split: {split}")

    cases: List[LogicFixtureCase] = []
    for group, category, function_name in groups:
        for language in ("python", "javascript"):
            cases.extend([
                _build_case(language=language, source_group=group, category=category, variant="vulnerable_reachable", function_name=function_name),
                _build_case(language=language, source_group=group, category=category, variant="fixed_reachable", function_name=function_name),
                _build_case(language=language, source_group=group, category=category, variant="safe_similar", function_name=function_name),
                _build_case(language=language, source_group=group, category=category, variant="vulnerable_unreachable", function_name=function_name, reachable=False),
            ])
    return cases


def _function_definition_line(code: str, function_name: str) -> Optional[int]:
    pattern = re.compile(rf"\b(?:def|function)\s+{re.escape(function_name)}\b")
    for index, line in enumerate(code.splitlines(), start=1):
        if pattern.search(line):
            return index
    return None


def _shape(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    if value is None:
        return "null"
    return type(value).__name__


def _typed_outcome(case: LogicFixtureCase, result: Any, error_name: str) -> Dict[str, Any]:
    if case.category == "state_transition":
        actual_state = result.get("state") if isinstance(result, dict) else None
        violation = case.variant == "vulnerable_reachable" and actual_state == "shipped"
        fixed_clean = case.variant in {"fixed_reachable", "safe_similar"} and bool(error_name in {"ValueError", "Error"})
        return {
            "effect": "state_transition",
            "state_changed": bool(actual_state == "shipped"),
            "invalid_transition_observed": violation,
            "fixed_control_clean": fixed_clean,
            "error_shape": error_name or "none",
        }
    first_owner = second_owner = None
    if isinstance(result, (list, tuple)) and len(result) >= 2:
        if isinstance(result[0], dict):
            first_owner = result[0].get("owner")
        if isinstance(result[1], dict):
            second_owner = result[1].get("owner")
    leak = case.variant == "vulnerable_reachable" and first_owner == second_owner == "alice"
    fixed_clean = case.variant in {"fixed_reachable", "safe_similar"} and first_owner == "alice" and second_owner == "bob"
    return {
        "effect": "cache_context",
        "first_owner_shape": bool(first_owner),
        "second_owner_shape": bool(second_owner),
        "identity_confusion_observed": leak,
        "fixed_control_clean": fixed_clean,
        "error_shape": error_name or "none",
    }


def _python_execute(case: LogicFixtureCase) -> FixtureExecution:
    library_module = types.ModuleType("pg429_lib")
    app_module = types.ModuleType("pg429_app")
    library_module.__file__ = case.library_path
    app_module.__file__ = case.app_path
    old_library = sys.modules.get("pg429_lib")
    old_app = sys.modules.get("pg429_app")
    sys.modules["pg429_lib"] = library_module
    sys.modules["pg429_app"] = app_module
    frames: List[InvocationFrame] = []
    trace_hits: List[Tuple[str, int]] = []
    library_call_count = 0
    error_name = ""
    result: Any = None

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        nonlocal library_call_count
        filename = str(frame.f_code.co_filename)
        if filename not in {case.library_path, case.app_path}:
            return tracer
        role = "library" if filename == case.library_path else "application"
        if event == "call":
            function_name = str(frame.f_code.co_name)
            if function_name != "<module>":
                frames.append(InvocationFrame(
                    file_path=filename,
                    function=function_name,
                    role=role,
                    definition_line=int(frame.f_code.co_firstlineno),
                ))
                if role == "library":
                    library_call_count += 1
        elif event == "line":
            trace_hits.append((filename, int(frame.f_lineno)))
        return tracer

    try:
        exec(compile(case.library_code, case.library_path, "exec"), library_module.__dict__)
        exec(compile(case.app_code, case.app_path, "exec"), app_module.__dict__)
        sys.settrace(tracer)
        result = app_module.handle(*case.inputs)
    except Exception as exc:
        error_name = type(exc).__name__
    finally:
        sys.settrace(None)
        if old_library is None:
            sys.modules.pop("pg429_lib", None)
        else:
            sys.modules["pg429_lib"] = old_library
        if old_app is None:
            sys.modules.pop("pg429_app", None)
        else:
            sys.modules["pg429_app"] = old_app

    pre_state = {"state": "cancelled"} if case.category == "state_transition" else {"first_user": "alice", "second_user": "bob"}
    post_state = {"state": (result.get("state") if isinstance(result, dict) else "error")} if case.category == "state_transition" else {"result_shape": _shape(result)}
    witness = InvocationWitness(
        language="python",
        entry_file=case.app_path,
        entry_function=case.app_function,
        frames=frames_from_trace(frames),
        observed_effect="state_transition" if case.category == "state_transition" else "cache_context",
        pre_state=pre_state,
        post_state=post_state,
        return_shape=_shape(result),
        exception_shape=error_name or "none",
        call_count=library_call_count,
        source_hashes=source_hashes(case.files),
        trace_line_hits=tuple(trace_hits[:128]),
    )
    return FixtureExecution(case=case, witness=witness, typed_outcome=_typed_outcome(case, result, error_name))


def _javascript_execute(case: LogicFixtureCase) -> FixtureExecution:
    runner = r"""const app = require(process.argv[2]);
const args = JSON.parse(process.argv[3]);
globalThis.__pg429_events = [];
try {
  const result = app.handle(...args);
  process.stdout.write(JSON.stringify({ok: true, result, events: globalThis.__pg429_events}));
} catch (error) {
  process.stdout.write(JSON.stringify({ok: false, error: String(error && error.name || "Error"), events: globalThis.__pg429_events}));
}
"""
    result: Any = None
    error_name = ""
    events: List[Mapping[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="pg429_hllr_") as temp_dir:
        root = Path(temp_dir)
        lib_file = root / case.library_path
        app_file = root / case.app_path
        runner_file = root / "runner.js"
        lib_file.write_text(case.library_code, encoding="utf-8")
        app_file.write_text(case.app_code, encoding="utf-8")
        runner_file.write_text(runner, encoding="utf-8")
        completed = subprocess.run(
            ["node", str(runner_file), str(app_file), json.dumps(list(case.inputs), ensure_ascii=False)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"local node fixture failed: {completed.returncode}")
        payload = json.loads(completed.stdout or "{}")
        result = payload.get("result")
        error_name = str(payload.get("error") or "") if not payload.get("ok") else ""
        events = list(payload.get("events") or [])

    frames: List[InvocationFrame] = []
    library_call_count = 0
    for event in events[:64]:
        role = str(event.get("role") or "runtime")
        function_name = str(event.get("function") or "")
        if not function_name or role not in {"application", "library"}:
            continue
        path = case.library_path if role == "library" else case.app_path
        line = _function_definition_line(case.library_code if role == "library" else case.app_code, function_name)
        frames.append(InvocationFrame(file_path=path, function=function_name, role=role, definition_line=line))
        if role == "library":
            library_call_count += 1

    pre_state = {"state": "cancelled"} if case.category == "state_transition" else {"first_user": "alice", "second_user": "bob"}
    post_state = {"state": (result.get("state") if isinstance(result, dict) else "error")} if case.category == "state_transition" else {"result_shape": _shape(result)}
    witness = InvocationWitness(
        language="javascript",
        entry_file=case.app_path,
        entry_function=case.app_function,
        frames=frames_from_trace(frames),
        observed_effect="state_transition" if case.category == "state_transition" else "cache_context",
        pre_state=pre_state,
        post_state=post_state,
        return_shape=_shape(result),
        exception_shape=error_name or "none",
        call_count=library_call_count,
        source_hashes=source_hashes(case.files),
        trace_line_hits=(),
    )
    return FixtureExecution(case=case, witness=witness, typed_outcome=_typed_outcome(case, result, error_name))


def execute_fixture(case: LogicFixtureCase) -> FixtureExecution:
    """Execute one local fixture and return a bounded runtime witness."""
    if case.language == "python":
        return _python_execute(case)
    if case.language == "javascript":
        return _javascript_execute(case)
    raise ValueError(f"unsupported fixture language: {case.language}")


__all__ = [
    "FixtureExecution",
    "LogicFixtureCase",
    "execute_fixture",
    "make_fixture_cases",
]
