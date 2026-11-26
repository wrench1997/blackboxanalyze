"""Target adapter and typed oracle for the disposable codex-vuln-lab.

The generic crawler can discover a surface, but it cannot infer whether a
response difference is the intended lab effect.  This adapter binds the
observed route to the synthetic lab's reset endpoint, matched clean route,
role pair, and evaluator-only DOM/storage checks.  It is intentionally not a
generic web rule and is never selected implicitly for an arbitrary URL.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from .lab_active_probe import _fetch, _mark_projection, _origin, _sha256


ADAPTER_NAME = "codex-vuln-lab-v2"
ADAPTER_SCHEMA = "sift-codex-vuln-lab-adapter-v3"
XSS_FAMILIES = frozenset({"reflected_xss", "stored_xss", "dom_xss_surface"})


def _json(projection: Mapping[str, Any]) -> Mapping[str, Any]:
    return projection.get("json") or {}


def _tokens(projection: Mapping[str, Any]) -> set[str]:
    return set(_json(projection).get("tokens") or [])


def _booleans(projection: Mapping[str, Any]) -> Mapping[str, bool]:
    return _json(projection).get("booleans") or {}


def _numbers(projection: Mapping[str, Any]) -> Mapping[str, int | float]:
    return _json(projection).get("numbers") or {}


def _row_count(projection: Mapping[str, Any] | None) -> int | None:
    if not isinstance(projection, Mapping):
        return None
    value = _numbers(projection).get("rows")
    return value if type(value) is int and value >= 0 else None


def _replace_vuln_path(url: str) -> str | None:
    parsed = urlsplit(url)
    if "/vuln/" not in parsed.path:
        return None
    path = parsed.path.replace("/vuln/", "/clean/", 1)
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def _request_copy(request: Mapping[str, Any], *, url: str | None = None, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
    copied = copy.deepcopy(dict(request))
    if url is not None:
        copied["url"] = url
    if headers is not None:
        copied["headers"] = dict(headers)
    return copied


class CodexVulnLabAdapter:
    name = ADAPTER_NAME
    schema_version = ADAPTER_SCHEMA

    def validate_origin(self, origin: str) -> None:
        parsed = urlsplit(origin)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("codex-vuln-lab adapter only accepts loopback targets")

    async def reset(self, client: httpx.AsyncClient, origin: str) -> dict[str, Any]:
        projection, _ = await _fetch(client, "GET", f"{origin}/reset")
        tokens = _tokens(projection)
        clean = projection.get("status_code") == 200 and "LAB_RESET" in tokens and _booleans(projection).get("clean") is True
        return {
            "status": "fresh_reset" if clean else "reset_failed",
            "clean": clean,
            "projection": projection,
            "evidence_sha256": _sha256(projection),
        }

    def negative_request(self, plan: Mapping[str, Any], origin: str) -> dict[str, Any] | None:
        candidate = plan.get("candidate")
        if not isinstance(candidate, Mapping):
            return None
        clean_url = _replace_vuln_path(str(candidate.get("url", "")))
        if not clean_url:
            return None
        return _request_copy(candidate, url=clean_url)

    def verification_requests(self, plan: Mapping[str, Any], origin: str, marker: str) -> list[dict[str, Any]]:
        family = str(plan.get("family", ""))
        path = str(plan.get("path", ""))
        if family == "stored_xss" and "/stored-xss" in path:
            return [{"label": "stored_sink", "request": {"method": "GET", "url": f"{origin}/vuln/stored-xss/view", "headers": {}, "form": None, "content": None}}]
        if family == "dom_xss_surface" and "/dom" in path:
            return [{"label": "dom_evaluator", "request": {"method": "GET", "url": f"{origin}/__evaluator/dom?{urlencode({'marker': marker})}", "headers": {}, "form": None, "content": None}}]
        return []

    def _negative_clean(self, family: str, candidate: Mapping[str, Any], negative: Mapping[str, Any] | None) -> bool:
        if negative is None:
            return False
        tokens = _tokens(negative)
        booleans = _booleans(negative)
        if family in {"reflected_xss", "stored_xss", "dom_xss_surface"}:
            return not bool(negative.get("marker_html_context"))
        if family == "sql_injection":
            return "DIFFERENTIAL" not in tokens and negative.get("status_class") != "5xx"
        if family == "ssrf_internal":
            return "SSRF_DIFFERENTIAL" not in tokens
        if family == "xxe_local_entity":
            return "XXE_DIFFERENTIAL" not in tokens
        if family == "path_traversal":
            return "TRAVERSAL_DIFFERENTIAL" not in tokens
        if family == "csrf_state_change":
            return booleans.get("state_changed") is not True
        if family == "open_redirect":
            return not bool(negative.get("location_present"))
        if family == "logic_replay":
            return int(_numbers(negative).get("count", 0)) <= 1
        if family in {"logic_boundary", "parameter_tampering"}:
            return booleans.get("state_changed") is not True and not ("ORDER_TAMPER" in tokens)
        if family == "workflow_state_machine":
            return "WORKFLOW_BYPASS" not in tokens and booleans.get("state_changed") is not True
        if family == "command_injection":
            return "CMD_DIFFERENTIAL" not in tokens and "CMD_EXECUTED" not in tokens
        if family == "ssti":
            return "SSTI_DIFFERENTIAL" not in tokens and "SSTI_RENDERED" not in tokens
        return False

    def evaluate_standard(
        self,
        plan: Mapping[str, Any],
        *,
        observation: Mapping[str, Any],
        candidate: Mapping[str, Any],
        reference: Mapping[str, Any] | None = None,
        replay: Mapping[str, Any] | None,
        negative: Mapping[str, Any] | None,
        verifications: Mapping[str, Mapping[str, Any]],
        reset: Mapping[str, Any],
        marker: str,
    ) -> dict[str, Any]:
        family = str(plan.get("family", ""))
        candidate_view = verifications.get("stored_sink", candidate)
        dom_view = verifications.get("dom_evaluator", candidate)
        candidate_tokens = _tokens(candidate_view)
        candidate_booleans = _booleans(candidate_view)
        candidate_numbers = _numbers(candidate_view)
        replay_numbers = _numbers(replay or {})
        candidate_rows = _row_count(candidate_view)
        reference_rows = _row_count(reference)
        replay_rows = _row_count(replay)
        negative_rows = _row_count(negative)
        sql_observation_incomplete = False
        if family in {"reflected_xss", "stored_xss"}:
            signal = bool(candidate_view.get("marker_html_context") or candidate_view.get("marker_reflected"))
        elif family == "dom_xss_surface":
            # The evaluator only checks server-side propagation. It neither
            # renders the page nor observes script execution in Chromium.
            signal = ("DOM_MARKER_PROPAGATED" in _tokens(dom_view) or
                      bool(candidate.get("marker_reflected")))
        elif family == "sql_injection":
            # A status or canned marker alone is not an SQL effect. Require a
            # stable result-cardinality increase over the submitted baseline.
            signal = (candidate_rows is not None and reference_rows is not None and
                candidate_rows > reference_rows)
        elif family == "ssrf_internal":
            signal = "SSRF_DIFFERENTIAL" in candidate_tokens
        elif family == "xxe_local_entity":
            signal = "XXE_DIFFERENTIAL" in candidate_tokens
        elif family == "path_traversal":
            signal = "TRAVERSAL_DIFFERENTIAL" in candidate_tokens
        elif family == "csrf_state_change":
            signal = candidate_booleans.get("state_changed") is True
        elif family == "open_redirect":
            signal = bool(candidate.get("location_present"))
        elif family == "logic_replay":
            signal = int(replay_numbers.get("count", 0)) >= 2
        elif family in {"logic_boundary", "parameter_tampering"}:
            signal = "ORDER_TAMPER" in candidate_tokens
        elif family == "workflow_state_machine":
            signal = "WORKFLOW_BYPASS" in candidate_tokens
        elif family == "command_injection":
            signal = "CMD_DIFFERENTIAL" in candidate_tokens or "CMD_EXECUTED" in candidate_tokens
        elif family == "ssti":
            signal = "SSTI_DIFFERENTIAL" in candidate_tokens or "SSTI_RENDERED" in candidate_tokens
        else:
            signal = bool(observation.get("candidate_signal"))
        negative_clean = self._negative_clean(family, candidate, negative)
        reference_clean = (
            self._negative_clean(family, candidate, reference)
            if isinstance(reference, Mapping) else False
        )
        sql_replay_stable = False
        if family == "sql_injection":
            # A parser/error response is not a typed SQL effect, but neither is
            # it a clean negative: the candidate and replay never yielded the
            # row-count evidence required by this oracle. Preserve that
            # uncertainty for the task report instead of collapsing it into
            # ``clean_observation``.
            sql_observation_incomplete = any(
                not isinstance(projection, Mapping) or
                projection.get("status_class") != "2xx" or row_count is None
                for projection, row_count in (
                    (candidate_view, candidate_rows),
                    (reference, reference_rows),
                    (replay, replay_rows),
                    (negative, negative_rows),
                )
            ) or reset.get("clean") is not True
            reference_clean = (reference_clean and reference_rows is not None and
                candidate_rows is not None and reference_rows < candidate_rows and
                reference.get("status_class") == "2xx")
            negative_clean = (negative_clean and negative_rows is not None and
                reference_rows is not None and negative_rows <= reference_rows and
                negative.get("status_class") == "2xx")
            sql_replay_stable = (candidate_rows is not None and replay_rows == candidate_rows and
                isinstance(replay, Mapping) and replay.get("status_class") == "2xx")
        # Reflected markup, stored markup, and server-side DOM-marker
        # propagation are useful candidates, but none proves executable XSS.
        # Keep these lanes below confirmation until a same-task browser
        # execution receipt supplies an independent typed effect.
        browser_execution_evidence = False
        typed_positive = bool(
            family not in XSS_FAMILIES and signal and reference_clean and negative_clean and
            reset.get("clean") is True and
            (family != "sql_injection" or sql_replay_stable)
        )
        xss_evidence_status = (
            "insufficient_browser_execution_evidence"
            if family in XSS_FAMILIES else None
        )
        oracle_status = xss_evidence_status or "available"
        if family == "sql_injection" and sql_observation_incomplete:
            oracle_status = "incomplete_response_observation"
        oracle = {
            "schema_version": "codex-vuln-lab-typed-oracle-v3",
            "oracle_name": f"codex_vuln_lab_{family}_v3",
            "status": oracle_status,
            "positive": typed_positive,
            "positive_authority": typed_positive,
            "candidate_signal": signal,
            "matched_reference_clean": reference_clean,
            "matched_negative_clean": negative_clean,
            "fresh_reset": reset.get("clean") is True,
            "evaluator_only": True,
        }
        if family == "sql_injection":
            oracle.update({
                "observation_complete": not sql_observation_incomplete,
                "replay_stable": sql_replay_stable,
                "row_counts": {
                    "candidate": candidate_rows,
                    "reference": reference_rows,
                    "replay": replay_rows,
                    "negative": negative_rows,
                },
            })
        if family in XSS_FAMILIES:
            oracle.update({
                "browser_script_execution_observed": browser_execution_evidence,
                "required_evidence": "same_task_browser_execution_receipt",
            })
        decision = "confirmed_positive" if typed_positive else (
            "candidate" if signal or sql_observation_incomplete else "clean_observation")
        return {"decision": decision, "typed_oracle": oracle}

    async def execute_custom(
        self,
        client: httpx.AsyncClient,
        plan: Mapping[str, Any],
        *,
        origin: str,
        marker: str,
    ) -> dict[str, Any] | None:
        if str(plan.get("family")) != "authorization_object":
            return None
        reset_before = await self.reset(client, origin)
        path = str(plan.get("path") or "/vuln/authz/item")
        candidate_url = f"{origin}{path}?object_id=2"
        own_url = f"{origin}{path}?object_id=1"
        clean_path = path.replace("/vuln/", "/clean/", 1)
        negative_url = f"{origin}{clean_path}?object_id=2"
        low = {"x-lab-role": "low"}
        high = {"x-lab-role": "high"}
        low_own, _ = await _fetch(client, "GET", own_url, headers=low)
        await self.reset(client, origin)
        low_candidate, _ = await _fetch(client, "GET", candidate_url, headers=low)
        await self.reset(client, origin)
        high_reference, _ = await _fetch(client, "GET", candidate_url, headers=high)
        await self.reset(client, origin)
        negative, _ = await _fetch(client, "GET", negative_url, headers=low)
        teardown = await self.reset(client, origin)
        candidate_tokens = _tokens(low_candidate)
        negative_clean = negative.get("status_class") == "4xx" and "AUTHZ_BYPASS" not in _tokens(negative)
        positive = (
            low_own.get("status_class") == "2xx"
            and low_candidate.get("status_class") == "2xx"
            and "AUTHZ_BYPASS" in candidate_tokens
            and high_reference.get("status_class") == "2xx"
            and negative_clean
            and reset_before.get("clean") is True
            and teardown.get("clean") is True
        )
        oracle = {
            "schema_version": "codex-vuln-lab-typed-oracle-v2",
            "oracle_name": "codex_vuln_lab_authorization_object_v2",
            "status": "available",
            "positive": positive,
            "positive_authority": positive,
            "role_pair": {"candidate": "low", "reference": "high"},
            # Authorization checks use a role-authorized reference, not a
            # clean/negative reference. Keep that distinction explicit in
            # the typed evidence contract.
            "matched_reference_authorized": high_reference.get("status_class") == "2xx",
            "matched_negative_clean": negative_clean,
            "fresh_reset": reset_before.get("clean") is True and teardown.get("clean") is True,
            "evaluator_only": True,
        }
        safe_plan = {key: value for key, value in plan.items() if key not in {"candidate", "control"}}
        return {
            **safe_plan,
            "status": "sent",
            "decision": "confirmed_positive" if positive else "candidate" if low_candidate.get("status_class") == "2xx" else "clean_observation",
            "typed_oracle": oracle,
            "responses": {"low_own": low_own, "low_candidate": low_candidate, "high_reference": high_reference, "negative": negative},
            "request_count": 4,
            "reset": {"before": reset_before, "teardown": teardown},
            "payload_manifest": {"kind": "role_object_pair", "field": plan.get("field_name"), "object_id": "2", "candidate_role": "low", "reference_role": "high"},
            "evidence_sha256": _sha256({"plan": safe_plan, "responses": {"low_own": low_own, "low_candidate": low_candidate, "high_reference": high_reference, "negative": negative}, "oracle": oracle}),
            "raw_response_body_stored": False,
        }


def get_lab_adapter(name: str | None, *, target_origin: str) -> CodexVulnLabAdapter | None:
    normalized = str(name or "generic").casefold()
    if normalized in {"", "generic", "none"}:
        return None
    if normalized != ADAPTER_NAME:
        raise ValueError(f"unknown active lab adapter: {name}")
    adapter = CodexVulnLabAdapter()
    adapter.validate_origin(target_origin)
    return adapter


__all__ = ["ADAPTER_NAME", "ADAPTER_SCHEMA", "CodexVulnLabAdapter", "get_lab_adapter"]
