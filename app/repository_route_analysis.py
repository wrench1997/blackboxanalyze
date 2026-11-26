"""Bounded static inventory of Python FastAPI route decorators.

This adapter links a literal FastAPI path/method decorator to the function it
decorates. It does not treat router mounts, dynamic paths, or unsupported
frameworks as registered routes. Literal route strings are used only to form
opaque hashes and are never included in the returned inventory.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Mapping

SCHEMA = "bba-python-fastapi-route-inventory-v1"
MAX_ROUTES = 128
MAX_AST_NODES_PER_FILE = 250_000
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_PARAM = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([A-Za-z_][A-Za-z0-9_]*))?\}\Z")
_METHODS = {
    "get": ("GET",), "post": ("POST",), "put": ("PUT",),
    "patch": ("PATCH",), "delete": ("DELETE",), "head": ("HEAD",),
    "options": ("OPTIONS",),
}
_MISSING = frozenset({
    "ast_node_limit", "dynamic_route_path", "handler_path_parameter_unbound",
    "method_set_not_static", "nested_route_registration_unresolved", "router_mount_unresolved", "route_path_not_absolute",
    "route_path_shape_unsupported", "unsupported_fastapi_owner",
})


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def _cpg_file_ref(task_id: str, selection_sha256: str, source_file_path: str,
        file_sha256: str) -> str:
    """Match the existing CPG file-ref contract, including Unicode paths."""
    body = [task_id, selection_sha256, source_file_path, file_sha256]
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _fastapi_imports(tree: ast.Module) -> tuple[dict[str, str], set[str]]:
    constructors: dict[str, str] = {}
    module_aliases: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "fastapi":
            for alias in node.names:
                if alias.name in {"FastAPI", "APIRouter"}:
                    constructors[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "fastapi":
                    module_aliases.add(alias.asname or "fastapi")
    return constructors, module_aliases


def _constructor_kind(call: ast.Call, constructors: Mapping[str, str], module_aliases: set[str]):
    if isinstance(call.func, ast.Name):
        return constructors.get(call.func.id)
    if (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and
            call.func.value.id in module_aliases and call.func.attr in {"FastAPI", "APIRouter"}):
        return call.func.attr
    return None


def _assigned_names(node: ast.Assign | ast.AnnAssign) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _static_path(call: ast.Call):
    if call.args:
        value = call.args[0]
    else:
        value = next((keyword.value for keyword in call.keywords if keyword.arg in {"path", "url"}), None)
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    return None


def _static_methods(call: ast.Call, decorator_name: str):
    if decorator_name in _METHODS:
        return list(_METHODS[decorator_name])
    keyword = next((item.value for item in call.keywords if item.arg == "methods"), None)
    if keyword is None:
        return ["GET"] if decorator_name == "api_route" else ["GET", "HEAD"]
    try:
        value = ast.literal_eval(keyword)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, (tuple, list)) or not value:
        return None
    if any(not isinstance(item, str) or not re.fullmatch(r"[A-Z]{1,12}", item) for item in value):
        return None
    return sorted(set(value))


def _path_shape(path: str):
    if (not path.startswith("/") or path.startswith("//") or "?" in path or "#" in path or
            "\\" in path or any(ord(char) < 32 or ord(char) == 127 for char in path)):
        return None
    if path == "/":
        return "/", 0, 0, [], []
    raw_segments = path[1:].split("/")
    if any(not segment for segment in raw_segments):
        return None
    shaped, literal_count, parameter_count, parameter_names, match_segments = [], 0, 0, [], []
    for segment in raw_segments:
        if "{" in segment or "}" in segment:
            match = _PARAM.fullmatch(segment)
            if not match:
                return None
            if match.group(2) not in {None, "str", "int", "float", "path"}:
                return None
            if match.group(2) == "path" and segment != raw_segments[-1]:
                return None
            shaped.append("{path_param}" + (":" + match.group(2) if match.group(2) else ""))
            parameter_count += 1
            parameter_names.append(match.group(1))
            match_segments.append({"kind": "parameter", "converter": match.group(2) or "default"})
        else:
            shaped.append("literal")
            literal_count += 1
            # Keep only a one-way, domain-separated segment digest. Raw route
            # literals never enter the event or renderer payload.
            match_segments.append({"kind": "literal", "sha256": _sha(["route-segment-v1", segment])})
    return "/" + "/".join(shaped), literal_count, parameter_count, parameter_names, match_segments


def _route_decorator(decorator, owners, constructors, module_aliases):
    if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
        return None
    if not isinstance(decorator.func.value, ast.Name):
        return None
    owner_kind = owners.get(decorator.func.value.id)
    method = decorator.func.attr
    if owner_kind not in {"FastAPI", "APIRouter"}:
        return None
    if method == "websocket":
        return {"unsupported": "websocket_route"}
    if method not in {*_METHODS, "api_route", "route"}:
        return None
    route_path = _static_path(decorator)
    methods = _static_methods(decorator, method)
    shape = _path_shape(route_path) if isinstance(route_path, str) else None
    return {"owner_kind": owner_kind, "method_name": method,
        "route_path": route_path, "methods": methods, "path_shape": shape}


def _file_routes(task_id: str, binding: Mapping, file_path: str, source: str):
    file_row = next(row for row in binding["files"] if row["path"] == file_path)
    file_sha = file_row["sha256"]
    file_ref = _sha({"task_id": task_id, "selection_sha256": binding["selection_sha256"],
        "path": file_path, "file_sha256": file_sha})
    try:
        tree = ast.parse(source, filename="selected_source")
    except (SyntaxError, UnicodeError, RecursionError, ValueError):
        return {"file_ref": file_ref, "file_sha256": file_sha,
            "state": "parse_failed", "route_count": 0, "diagnostic": "python_syntax_or_depth_error"}, []
    stack = [tree]
    node_count = 0
    while stack:
        node = stack.pop()
        node_count += 1
        if node_count > MAX_AST_NODES_PER_FILE:
            return {"file_ref": file_ref, "file_sha256": file_sha,
                "state": "partial", "route_count": 0, "diagnostic": "ast_node_limit"}, []
        stack.extend(ast.iter_child_nodes(node))

    constructors, module_aliases = _fastapi_imports(tree)
    owners: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
            kind = _constructor_kind(node.value, constructors, module_aliases)
            if kind:
                for name in _assigned_names(node):
                    owners[name] = kind
    routes = []
    unresolved = 0
    top_level_function_ids = {id(node) for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            parsed = _route_decorator(decorator, owners, constructors, module_aliases)
            if parsed is None:
                continue
            if "unsupported" in parsed:
                unresolved += 1
                continue
            route_path = parsed["route_path"]
            methods = parsed["methods"]
            path_shape = parsed["path_shape"]
            reason = None
            if not isinstance(route_path, str):
                reason = "dynamic_route_path"
            elif not route_path.startswith("/"):
                reason = "route_path_not_absolute"
            elif path_shape is None:
                reason = "route_path_shape_unsupported"
            elif methods is None:
                reason = "method_set_not_static"
            owner_kind = parsed["owner_kind"]
            nested_registration = id(node) not in top_level_function_ids
            registration = ("direct_fastapi_app_decorator" if owner_kind == "FastAPI"
                else "router_mount_unresolved")
            args = (list(node.args.posonlyargs) + list(node.args.args) +
                list(node.args.kwonlyargs))
            parameter_binding = "not_applicable"
            if path_shape is not None and path_shape[3]:
                parameter_binding = ("complete" if set(path_shape[3]).issubset(
                    {item.arg for item in args}) else "incomplete")
                if parameter_binding == "incomplete" and reason is None:
                    reason = "handler_path_parameter_unbound"
            if registration == "router_mount_unresolved" and reason is None:
                reason = "router_mount_unresolved"
            if nested_registration and reason is None:
                reason = "nested_route_registration_unresolved"
            if nested_registration:
                unresolved += 1
            normalized_methods = methods if isinstance(methods, list) else []
            shape = path_shape[0] if path_shape is not None else "not_observed"
            handler_line = node.lineno
            handler_code_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            handler_end_line = getattr(node, "end_lineno", node.lineno)
            handler_identity_sha256 = _sha(["handler-identity-v1", task_id,
                binding["selection_sha256"], file_path, node.name])
            handler_ref = _sha({"task_id": task_id, "selection_sha256": binding["selection_sha256"],
                "file_ref": file_ref, "file_sha256": file_sha,
                "handler_identity_sha256": handler_identity_sha256, "handler_line": handler_line})
            route_path_fingerprint = (_sha(["route-template-v1", task_id,
                binding["selection_sha256"], route_path]) if isinstance(route_path, str) else
                _sha(["dynamic-route-v1", task_id, binding["selection_sha256"], file_ref, decorator.lineno]))
            route_core = {
                "task_id": task_id, "selection_sha256": binding["selection_sha256"],
                "file_ref": file_ref, "file_sha256": file_sha,
                "route_path_fingerprint": route_path_fingerprint,
                "decorator_line": decorator.lineno, "handler_line": handler_line,
                "handler_code_line": handler_code_line, "handler_end_line": handler_end_line,
                "handler_identity_sha256": handler_identity_sha256, "handler_ref": handler_ref,
                "methods": normalized_methods, "owner_kind": owner_kind,
                "path_shape": shape,
                "literal_segment_count": path_shape[1] if path_shape is not None else 0,
                "parameter_segment_count": path_shape[2] if path_shape is not None else 0,
                "path_match_segments": path_shape[4] if path_shape is not None else [],
                "registration_state": registration,
                "path_parameter_binding": parameter_binding,
                "state": "static_candidate" if reason is None else "incomplete",
                "reason": reason,
            }
            route_ref = _sha({"schema": SCHEMA, **route_core})
            routes.append({
                "route_ref": route_ref, "source_file_path": file_path,
                "handler_identity_sha256": handler_identity_sha256,
                "route_path_fingerprint": route_path_fingerprint,
                "framework": "fastapi", **{key: value for key, value in route_core.items()
                    if key not in {"task_id", "selection_sha256"}},
            })
    file_state = "parsed" if unresolved == 0 else "partial"
    return {"file_ref": file_ref, "file_sha256": file_sha,
        "state": file_state, "route_count": len(routes),
        "diagnostic": "unsupported_route_surface" if unresolved else None}, routes


def analyze_route_inventory(task_id: str, binding: Mapping, selected: Mapping[str, str]) -> dict:
    """Return source-bound route candidates without route literals or source text."""
    files = []
    candidates = []
    failed = 0
    unsupported = 0
    for file_path, source in sorted(selected.items()):
        if not file_path.endswith(".py"):
            unsupported += 1
            file_row = next(row for row in binding["files"] if row["path"] == file_path)
            file_ref = _sha({"task_id": task_id, "selection_sha256": binding["selection_sha256"],
                "path": file_path, "file_sha256": file_row["sha256"]})
            files.append({"file_ref": file_ref,
                "file_sha256": file_row["sha256"],
                "state": "unsupported", "route_count": 0, "diagnostic": "framework_adapter_not_available"})
            continue
        file_row, routes = _file_routes(task_id, binding, file_path, source)
        files.append(file_row)
        failed += file_row["state"] == "parse_failed"
        candidates.extend(routes)
    candidates.sort(key=lambda row: (row["file_ref"], row["decorator_line"], row["route_ref"]))
    omitted = max(0, len(candidates) - MAX_ROUTES)
    visible = candidates[:MAX_ROUTES]
    coverage = ("complete_for_python_fastapi_direct_decorators"
        if not unsupported and not failed and all(row["state"] == "parsed" for row in files)
        else "partial")
    body = {
        "schema": SCHEMA, "task_id": task_id,
        "selection_sha256": binding["selection_sha256"],
        "state": "observed" if visible else "no_supported_route_found",
        "coverage": coverage, "files_total": len(files),
        "files_parsed": sum(row["state"] == "parsed" for row in files),
        "files_partial": sum(row["state"] == "partial" for row in files),
        "files_failed": failed, "files_unsupported": unsupported,
        "candidate_count": len(candidates),
        "static_candidate_count": sum(row["state"] == "static_candidate" for row in candidates),
        "incomplete_candidate_count": sum(row["state"] == "incomplete" for row in candidates),
        "routes_omitted": omitted, "files": files, "routes": visible,
    }
    body["route_manifest_sha256"] = _sha({
        "schema": SCHEMA, "task_id": task_id,
        "selection_sha256": binding["selection_sha256"],
        "coverage": coverage,
        "route_refs": [row["route_ref"] for row in visible],
        "routes_omitted": omitted,
    })
    return body


def validate_route_inventory(inventory, task_id: str, binding: Mapping, selected: Mapping[str, str]) -> bool:
    """Recompute the inventory from the exact source selection before use."""
    if not isinstance(inventory, Mapping):
        return False
    try:
        expected = analyze_route_inventory(task_id, binding, selected)
    except (ValueError, TypeError, RecursionError, KeyError):
        return False
    return dict(inventory) == expected


def validate_route_inventory_receipt(inventory, *, task_id, selection_sha256):
    """Validate a persisted inventory without retaining the selected source."""
    if not isinstance(inventory, Mapping):
        return False
    try:
        if (set(inventory) != {
                "schema", "task_id", "selection_sha256", "state", "coverage", "files_total",
                "files_parsed", "files_partial", "files_failed", "files_unsupported", "candidate_count",
                "static_candidate_count", "incomplete_candidate_count", "routes_omitted", "files", "routes",
                "route_manifest_sha256"} or inventory.get("schema") != SCHEMA or
                inventory.get("task_id") != task_id or inventory.get("selection_sha256") != selection_sha256 or
                inventory.get("state") not in {"observed", "no_supported_route_found"} or
                inventory.get("coverage") not in {"complete_for_python_fastapi_direct_decorators", "partial"}):
            return False
        count_keys = ("files_total", "files_parsed", "files_partial", "files_failed", "files_unsupported",
            "candidate_count", "static_candidate_count", "incomplete_candidate_count", "routes_omitted")
        if any(type(inventory.get(key)) is not int or not 0 <= inventory[key] <= 1_000_000
                for key in count_keys):
            return False
        files, routes = inventory["files"], inventory["routes"]
        if (not isinstance(files, list) or not isinstance(routes, list) or
                len(files) != inventory["files_total"] or len(files) > 48 or len(routes) > MAX_ROUTES or
                inventory["candidate_count"] != len(routes) + inventory["routes_omitted"] or
                sum(inventory[key] for key in ("files_parsed", "files_partial", "files_failed", "files_unsupported")) != len(files)):
            return False
        file_refs = set()
        for row in files:
            if (not isinstance(row, Mapping) or set(row) != {
                    "file_ref", "file_sha256", "state", "route_count", "diagnostic"} or
                    not _HASH.fullmatch(str(row.get("file_ref", ""))) or
                    not _HASH.fullmatch(str(row.get("file_sha256", ""))) or
                    row.get("state") not in {"parsed", "partial", "parse_failed", "incomplete", "unsupported"} or
                    type(row.get("route_count")) is not int or not 0 <= row["route_count"] <= MAX_ROUTES or
                    row.get("diagnostic") not in {None, "unsupported_route_surface", "framework_adapter_not_available",
                        "python_syntax_or_depth_error", "ast_node_limit"}):
                return False
            file_refs.add(row["file_ref"])
        seen_routes, static_count, incomplete_count = set(), 0, 0
        route_keys = {"route_ref", "handler_ref", "source_file_path", "handler_identity_sha256",
            "route_path_fingerprint", "file_ref", "file_sha256", "decorator_line",
            "handler_line", "handler_code_line", "handler_end_line", "framework", "methods", "owner_kind", "path_shape",
            "literal_segment_count", "parameter_segment_count", "path_match_segments",
            "registration_state", "path_parameter_binding", "state", "reason"}
        for row in routes:
            if (not isinstance(row, Mapping) or set(row) != route_keys or
                    not _HASH.fullmatch(str(row.get("route_ref", ""))) or
                    not _HASH.fullmatch(str(row.get("handler_ref", ""))) or
                    not _HASH.fullmatch(str(row.get("handler_identity_sha256", ""))) or
                    not _HASH.fullmatch(str(row.get("route_path_fingerprint", ""))) or
                    not _HASH.fullmatch(str(row.get("file_ref", ""))) or
                    not _HASH.fullmatch(str(row.get("file_sha256", ""))) or
                    row.get("file_ref") not in file_refs or row.get("framework") != "fastapi" or
                    not isinstance(row.get("source_file_path"), str) or
                    not 1 <= len(row["source_file_path"]) <= 512 or
                    "\\" in row["source_file_path"] or ":" in row["source_file_path"] or
                    any(part in {"", ".", ".."} for part in row["source_file_path"].split("/")) or
                    _sha({"task_id": task_id, "selection_sha256": selection_sha256,
                        "path": row["source_file_path"], "file_sha256": row["file_sha256"]}) != row["file_ref"] or
                    type(row.get("decorator_line")) is not int or row["decorator_line"] < 1 or
                    type(row.get("handler_line")) is not int or row["handler_line"] < 1 or
                    type(row.get("handler_code_line")) is not int or row["handler_code_line"] < 1 or
                    type(row.get("handler_end_line")) is not int or row["handler_end_line"] < row["handler_line"] or
                    not isinstance(row.get("methods"), list) or
                    (row.get("state") == "static_candidate" and not row["methods"]) or
                    any(not isinstance(method, str) or not re.fullmatch(r"[A-Z]{1,12}", method)
                        for method in row["methods"]) or row["methods"] != sorted(set(row["methods"])) or
                    row.get("owner_kind") not in {"FastAPI", "APIRouter"} or
                    not isinstance(row.get("path_shape"), str) or len(row["path_shape"]) > 512 or
                    type(row.get("literal_segment_count")) is not int or row["literal_segment_count"] < 0 or
                    type(row.get("parameter_segment_count")) is not int or row["parameter_segment_count"] < 0 or
                    row.get("registration_state") not in {"direct_fastapi_app_decorator", "router_mount_unresolved"} or
                    row.get("path_parameter_binding") not in {"complete", "incomplete", "not_applicable"} or
                    row.get("state") not in {"static_candidate", "incomplete"} or
                    row.get("reason") not in {None, *_MISSING}):
                return False
            segments = row.get("path_match_segments")
            if not isinstance(segments, list) or len(segments) != row["literal_segment_count"] + row["parameter_segment_count"]:
                return False
            for segment in segments:
                if (not isinstance(segment, Mapping) or segment.get("kind") not in {"literal", "parameter"} or
                        (segment["kind"] == "literal" and
                         (set(segment) != {"kind", "sha256"} or not _HASH.fullmatch(str(segment.get("sha256", ""))))) or
                        (segment["kind"] == "parameter" and
                         (set(segment) != {"kind", "converter"} or segment.get("converter") not in {"default", "str", "int", "float", "path"}))):
                    return False
            if row["state"] == "static_candidate":
                static_count += 1
                if row["reason"] is not None:
                    return False
            else:
                incomplete_count += 1
                if row["reason"] is None:
                    return False
            if row["route_ref"] in seen_routes:
                return False
            seen_routes.add(row["route_ref"])
        if (static_count != inventory["static_candidate_count"] or
                incomplete_count != inventory["incomplete_candidate_count"] or
                inventory["state"] != ("observed" if routes else "no_supported_route_found")):
            return False
        for row in routes:
            expected_handler = _sha({"task_id": task_id, "selection_sha256": selection_sha256,
                "file_ref": row["file_ref"], "file_sha256": row["file_sha256"],
                "handler_identity_sha256": row["handler_identity_sha256"],
                "handler_line": row["handler_line"]})
            expected_route = _sha({"schema": SCHEMA, "task_id": task_id,
                "selection_sha256": selection_sha256,
                **{key: row[key] for key in ("file_ref", "file_sha256", "route_path_fingerprint",
                    "decorator_line", "handler_line", "handler_code_line", "handler_end_line",
                    "handler_identity_sha256", "handler_ref", "methods", "owner_kind", "path_shape",
                    "literal_segment_count", "parameter_segment_count", "path_match_segments",
                    "registration_state", "path_parameter_binding", "state", "reason")}})
            if row["handler_ref"] != expected_handler or row["route_ref"] != expected_route:
                return False
        expected_manifest = _sha({"schema": SCHEMA, "task_id": task_id,
            "selection_sha256": selection_sha256, "coverage": inventory["coverage"],
            "route_refs": [row["route_ref"] for row in routes],
            "routes_omitted": inventory["routes_omitted"]})
        return inventory.get("route_manifest_sha256") == expected_manifest
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


def public_route_inventory(inventory):
    """Project only bounded, de-identified route/handler references."""
    if not isinstance(inventory, Mapping) or inventory.get("schema") != SCHEMA:
        return {"schema": SCHEMA, "state": "not_observed", "route_manifest_sha256": None,
            "candidate_count": 0, "static_candidate_count": 0,
            "incomplete_candidate_count": 0, "routes_omitted": 0, "routes": []}
    routes = []
    for row in inventory.get("routes", [])[:MAX_ROUTES]:
        if (not isinstance(row, Mapping) or not _HASH.fullmatch(str(row.get("route_ref", ""))) or
                not _HASH.fullmatch(str(row.get("handler_ref", ""))) or
                not _HASH.fullmatch(str(row.get("file_sha256", "")))):
            continue
        cpg_file_ref = None
        source_file_path = row.get("source_file_path")
        if isinstance(source_file_path, str):
            cpg_file_ref = _cpg_file_ref(inventory.get("task_id"), inventory.get("selection_sha256"),
                source_file_path, row["file_sha256"])
        routes.append({key: row.get(key) for key in (
            "route_ref", "handler_ref", "file_ref", "file_sha256", "decorator_line",
            "handler_line", "handler_end_line", "framework", "methods", "path_shape",
            "literal_segment_count", "parameter_segment_count", "registration_state",
            "path_parameter_binding", "state", "reason")})
        routes[-1]["cpg_file_ref"] = cpg_file_ref
    result = {key: inventory.get(key) for key in (
        "schema", "task_id", "selection_sha256", "state", "coverage", "files_total",
        "files_parsed", "files_partial", "files_failed", "files_unsupported", "candidate_count",
        "static_candidate_count", "incomplete_candidate_count", "routes_omitted", "route_manifest_sha256")}
    result["routes"] = routes
    result["files"] = [{key: row.get(key) for key in (
        "file_ref", "file_sha256", "state", "route_count", "diagnostic")}
        for row in inventory.get("files", []) if isinstance(row, Mapping)]
    return result


def route_matches_observation(route, method, path):
    """Match a concrete observed path against opaque static route segments."""
    if (not isinstance(route, Mapping) or route.get("state") != "static_candidate" or
            route.get("registration_state") != "direct_fastapi_app_decorator" or
            route.get("path_parameter_binding") not in {"complete", "not_applicable"} or
            not isinstance(method, str) or method not in route.get("methods", []) or
            not isinstance(path, str) or not path.startswith("/") or
            path.startswith("//") or any(c in path for c in ("?", "#", "\\"))):
        return False
    expected = route.get("path_match_segments")
    if not isinstance(expected, list):
        return False
    actual = [] if path == "/" else path[1:].split("/")
    greedy_path = bool(expected and expected[-1].get("kind") == "parameter" and
        expected[-1].get("converter") == "path")
    if ((not greedy_path and len(actual) != len(expected)) or
            (greedy_path and len(actual) < len(expected)) or any(not item for item in actual)):
        return False
    compared = expected[:-1] if greedy_path else expected
    for segment, value in zip(compared, actual):
        if not isinstance(segment, Mapping):
            return False
        if segment.get("kind") == "parameter":
            continue
        if segment.get("kind") != "literal" or segment.get("sha256") != _sha(["route-segment-v1", value]):
            return False
    return True


def matched_runtime_handler(route_inventory, method, path, source_file_path, code_first_line):
    """Resolve a tracer's actual code location against one static route candidate."""
    if not isinstance(route_inventory, Mapping) or type(code_first_line) is not int or code_first_line < 1:
        return None, "route_inventory_missing"
    if not isinstance(source_file_path, str):
        return None, "runtime_handler_location_missing"
    matches = [route for route in route_inventory.get("routes", [])
        if route_matches_observation(route, method, path) and
        route.get("source_file_path") == source_file_path and
        route.get("handler_code_line") == code_first_line]
    if len(matches) != 1:
        return None, "route_match_ambiguous" if matches else "runtime_handler_not_in_source_snapshot"
    return matches[0], None
