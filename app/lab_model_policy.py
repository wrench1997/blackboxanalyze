"""Model-guided abstract action selection for the active lab runner.

The policy is deliberately placed between crawl-grounded planning and the
target adapter.  It calls the existing PG-380 Rule-IR reasoner with a small
abstract observation and never passes a URL, route literal, payload, response
body, evaluator answer, or typed-oracle result to that reasoner.  The adapter
binds the returned abstract variant to an already reviewed local template.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .pg380_abstract_probe_reasoner import derive_abstract_probe_plan


MODEL_SCHEMA = "sift-lab-model-guided-policy-v1"
SUPPORTED_MODEL_MODES = frozenset({"off", "pg380_reasoner"})


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _normal(value: Any, default: str = "unknown") -> str:
    text = str(value if value is not None else default).casefold().replace("-", "_")
    return text or default


def _abstract_role(field: Any, method: str) -> str:
    name = str(field or "").casefold()
    if not name:
        return "none"
    if name in {"q", "query", "search", "name", "title", "comment", "body", "content", "message", "value"}:
        return "note_text" if name in {"comment", "body", "content", "message"} else "query_text"
    if name in {"id", "object_id", "user_id", "account_id", "resource_id", "record_id"}:
        return "record_cursor"
    if name in {"url", "uri", "link", "href", "callback"}:
        return "query_term"
    if name in {"next", "return", "return_url", "redirect", "dest", "destination", "continue"}:
        return "query_term"
    if name in {"file", "filename", "path", "template", "download", "resource"}:
        return "path_segment"
    if name in {"quantity", "price", "amount", "discount", "total", "metric"}:
        return "metric_group"
    if name in {"action", "state", "status", "step", "step_index"}:
        return "step_index"
    if method == "POST":
        return "form_field"
    return "query_term"


def _surface_for(field: Any, method: str, role: str, javascript_surface: Mapping[str, Any] | None = None) -> str:
    name = str(field or "").casefold()
    js = dict(javascript_surface or {})
    js_apis = {str(item).casefold() for item in js.get("api_kinds", []) if isinstance(item, str)}
    js_status = str(js.get("status") or "not_observed").casefold()
    sink_context = str(js.get("sink_context") or "sink_not_observed").casefold()
    unsafe_runtime = bool(
        js_status in {"parse_error", "partial_external_script"}
        or int(js.get("external_script_count", 0) or 0) > 0
        or js.get("external_or_dynamic_loader") is True
        or js.get("persistent_state") is True
        or js.get("dynamic_code") is True
        or sink_context in {"loader_sink", "code_sink", "dynamic_code_sink", "html_fragment_sink"}
    )
    if unsafe_runtime:
        # An observed script is not enough to authorize a literal probe when
        # the runtime path is external, persistent, dynamic-code, or only
        # partially observed.  Returning ``unknown`` makes PG-380 ASK.
        return "unknown"
    if sink_context in {"attribute_sink", "url_attribute_sink", "html_or_attribute_sink", "dom_attribute"}:
        return "html_attribute"
    if sink_context in {"text_sink", "dom_text", "template_text"}:
        return "html_text"
    if sink_context == "dom_property_sink":
        return "html_dom"
    if js_status == "observed" and js.get("semantic_projection_observed") is True:
        # The page script was observed but no source-to-sink relation was
        # recovered.  Previously this returned ``unknown`` (ASK), which was
        # too conservative for lab targets where the JS is simple and the
        # parameter name is a strong hint.  Now we fall through to the
        # parameter-name-based surface inference below.
        pass
    if js_status == "observed" and js_apis & {"document", "innerhtml", "queryselector", "queryselectorall", "dataset", "textcontent", "setattribute"}:
        if role in {"query_text", "query_term", "note_text", "dom_text", "form_field"}:
            if "textcontent" in js_apis and not js_apis.intersection({"dataset", "setattribute", "innerhtml"}):
                return "html_text"
            return "html_dom"
    if name in {"next", "return", "return_url", "redirect", "dest", "destination", "continue"}:
        return "redirect"
    if role == "path_segment":
        return "path_segment"
    if role in {"note_text", "display_text", "dom_text"}:
        return "html_text"
    if role in {"query_text", "query_term", "record_cursor"}:
        return "query"
    if role in {"metric_group", "step_index", "form_field", "sort_direction", "status_label"}:
        return "html_form" if method == "POST" else "query"
    return "html_form" if method == "POST" else "query"


def _response_shape(projection: Mapping[str, Any] | None, *, method: str, surface: str) -> str:
    if not isinstance(projection, Mapping):
        return "not_observed_shape"
    status_class = _normal(projection.get("status_class"), "unknown")
    content_type = _normal(projection.get("content_type"), "unknown")
    if bool(projection.get("location_present")):
        return f"{status_class}_redirect_shape"
    if "json" in content_type:
        return f"{status_class}_json_shape"
    if "html" in content_type:
        return f"{status_class}_html_shape"
    if surface == "redirect":
        return f"{status_class}_redirect_shape"
    return f"{status_class}_{surface}_shape"


def _shape_changed(control: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    fields = ("status_class", "content_type", "location_present", "location_origin", "marker_reflected", "marker_html_context")
    return any(control.get(field) != candidate.get(field) for field in fields)


def _feedback_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Project a sent result into feedback that cannot carry evaluator answers."""

    responses = result.get("responses")
    if not isinstance(responses, Mapping):
        return {"state": "reflected", "filter_class": "not_observed", "encoding_observed": "identity"}
    control = responses.get("control")
    candidate = responses.get("candidate")
    if not isinstance(control, Mapping) or not isinstance(candidate, Mapping):
        # Custom adapter lanes expose a role/shape pair rather than a normal
        # control response.  Treat that as an observed structured surface, not
        # as a typed positive.
        return {"state": "reflected", "filter_class": "not_observed", "encoding_observed": "identity"}
    status_class = _normal(candidate.get("status_class"), "unknown")
    if status_class in {"4xx", "5xx"}:
        return {"state": "filtered", "filter_class": "shape_filter", "encoding_observed": "identity"}
    if _shape_changed(control, candidate):
        return {"state": "reflected", "filter_class": "not_observed", "encoding_observed": "identity"}
    return {"state": "no_effect", "filter_class": "not_observed", "encoding_observed": "identity"}


class ModelGuidedProbePolicy:
    """Run PG-380 and use its action to gate and reprioritize probe plans."""

    def __init__(self, mode: str = "off") -> None:
        normalized = str(mode or "off").casefold()
        if normalized not in SUPPORTED_MODEL_MODES:
            raise ValueError(f"unknown active lab model mode: {mode}")
        self.mode = normalized
        self.enabled = normalized != "off"
        self.decisions: list[dict[str, Any]] = []
        self.action_changes = 0
        self.reprioritized_count = 0
        self.abstains = 0
        self._last_action: dict[str, str] = {}
        self._feedback: dict[str, dict[str, Any]] = {}
        self.payload_bindings = 0

    @staticmethod
    def _route_key(plan: Mapping[str, Any]) -> str:
        # This key stays evaluator-side and is only used to move a matching
        # one-variable variant to the front after abstract feedback.
        return _digest({"method": plan.get("method"), "path": plan.get("path"), "field": plan.get("field_name")})[:20]

    @staticmethod
    def _model_observation(plan: Mapping[str, Any], feedback: Mapping[str, Any] | None) -> dict[str, Any]:
        method = str(plan.get("method") or "GET").upper()
        role = _abstract_role(plan.get("field_name"), method)
        route_projection = plan.get("route_response_projection")
        if not isinstance(route_projection, Mapping):
            route_projection = None
        raw_js = route_projection.get("javascript_surface") if isinstance(route_projection, Mapping) else None
        raw_js = raw_js if isinstance(raw_js, Mapping) else {}
        semantic_projection_observed = any(
            key in raw_js for key in ("source_kind", "parser_kind", "normalization_chain", "source_to_sink_shape", "sink_context", "decoder_chain")
        )
        javascript_surface = {
            "status": _normal(raw_js.get("status"), "not_observed"),
            "script_count": min(max(int(raw_js.get("script_count", 0) or 0), 0), 8),
            "inline_script_count": min(max(int(raw_js.get("inline_script_count", 0) or 0), 0), 8),
            "external_script_count": min(max(int(raw_js.get("external_script_count", 0) or 0), 0), 8),
            "module_script_count": min(max(int(raw_js.get("module_script_count", 0) or 0), 0), 8),
            "api_kinds": sorted({str(item).casefold() for item in raw_js.get("api_kinds", []) if isinstance(item, str)})[:24],
            "keyword_kinds": sorted({str(item).casefold() for item in raw_js.get("keyword_kinds", []) if isinstance(item, str)})[:24],
            "source_kind": _normal(raw_js.get("source_kind"), "unknown_source"),
            "parser_kind": _normal(raw_js.get("parser_kind"), "none_observed"),
            "normalization_chain": [str(item).casefold() for item in raw_js.get("normalization_chain", []) if isinstance(item, str)][:12],
            "filter_shape": _normal(raw_js.get("filter_shape"), "none_observed"),
            "guard_shape": _normal(raw_js.get("guard_shape"), "none_observed"),
            "control_flow_shape": _normal(raw_js.get("control_flow_shape"), "straight_line"),
            "event_shape": _normal(raw_js.get("event_shape"), "none_observed"),
            "ast_shape": _normal(raw_js.get("ast_shape"), "expression_only"),
            "source_to_sink_shape": _normal(raw_js.get("source_to_sink_shape"), "unknown_source_path"),
            "sink_context": _normal(raw_js.get("sink_context"), "sink_not_observed"),
            "decoder_chain": [str(item).casefold() for item in raw_js.get("decoder_chain", []) if isinstance(item, str)][:12],
            "filter_stage": _normal(raw_js.get("filter_stage"), "none_observed"),
            "guard_precedence": _normal(raw_js.get("guard_precedence"), "not_observed"),
            "external_or_dynamic_loader": bool(raw_js.get("external_or_dynamic_loader") is True),
            "persistent_state": bool(raw_js.get("persistent_state") is True),
            "dynamic_code": bool(raw_js.get("dynamic_code") is True),
            "semantic_projection_observed": semantic_projection_observed,
            "execution_performed": False,
        }
        surface = _surface_for(plan.get("field_name"), method, role, javascript_surface)
        prior = dict(feedback or {"state": "baseline", "filter_class": "not_observed", "encoding_observed": "identity"})
        return {
            "method": method,
            "surface_context": surface,
            "parameter_role": role,
            "filter_feedback": {
                "state": _normal(prior.get("state"), "baseline"),
                "filter_class": _normal(prior.get("filter_class"), "not_observed"),
                "encoding_observed": _normal(prior.get("encoding_observed"), "identity"),
            },
            "response_shape": _response_shape(route_projection, method=method, surface=surface),
            "negative_control": True,
            "javascript_surface": javascript_surface,
        }

    @staticmethod
    def _safe_output(raw: Mapping[str, Any]) -> dict[str, Any]:
        # PG-380 currently includes a legacy ``raw_payload: None`` sentinel in
        # its return object.  Do not copy that key into the report/model trace.
        allowed = {
            "schema_version",
            "status",
            "question",
            "ask_reason",
            "next_action",
            "repair_action",
            "wire_binding_requested",
            "safe_to_send",
            "rule_ir",
            "abstract_trace",
            "evaluator_binding",
        }
        return {key: raw[key] for key in allowed if key in raw}

    def decide(self, plan: Mapping[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        key = self._route_key(plan)
        observation = self._model_observation(plan, self._feedback.get(key))
        raw = derive_abstract_probe_plan(observation)
        output = self._safe_output(raw)
        rule_ir = output.get("rule_ir") if isinstance(output.get("rule_ir"), Mapping) else {}
        action = str(output.get("next_action") or rule_ir.get("next_action") or "ask")
        previous = self._last_action.get(key)
        changed = previous is not None and previous != action
        if changed:
            self.action_changes += 1
        if action == "ask":
            self.abstains += 1
        self._last_action[key] = action
        decision = {
            "schema_version": MODEL_SCHEMA,
            "enabled": True,
            "backend": "pg380_abstract_reasoner",
            "status": output.get("status", "unknown"),
            "next_action": action,
            "repair_action": output.get("repair_action") or rule_ir.get("repair_action", "none"),
            "probe_variant_ref": rule_ir.get("probe_variant_ref", "unknown"),
            "model_reason": output.get("ask_reason", "none"),
            "safe_to_send": False,
            "selected_by_model": action != "ask",
            "action_changed_from_previous": changed,
            "model_input_projection": observation,
            "model_output_projection": output,
            "model_input_sha256": raw.get("input_sha256", _digest(observation)),
            "route_abstract_digest": key,
            # This is an evaluator-side binding reference, not model output.
            "bound_template_ref": str(plan.get("payload_ref") or "adapter.template"),
            "wire_binding": "reviewed_target_adapter_template",
        }
        self.decisions.append(decision)
        return decision

    def observe(self, plan: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        key = self._route_key(plan)
        feedback = _feedback_from_result(result)
        self._feedback[key] = feedback
        next_decision = self.decide(plan)
        if next_decision is None:
            return None
        next_decision["after_failure_feedback"] = feedback
        next_decision["is_repair_transition"] = next_decision.get("next_action") in {"repair", "replay"}
        return next_decision

    def prioritize_after_feedback(
        self,
        pending: list[dict[str, Any]],
        plan: Mapping[str, Any],
        next_decision: Mapping[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Move related plans forward when the model requests repair/replay."""

        if not self.enabled or not next_decision or next_decision.get("next_action") not in {"repair", "replay"}:
            return pending
        key = self._route_key(plan)
        related = [item for item in pending if self._route_key(item) == key]
        if not related:
            return pending
        related_ids = {id(item) for item in related}
        self.reprioritized_count += len(related)
        return related + [item for item in pending if id(item) not in related_ids]

    def attach(self, item: dict[str, Any], decision: Mapping[str, Any] | None, after: Mapping[str, Any] | None = None) -> None:
        if decision is None:
            return
        item["model_decision"] = dict(decision)
        if item.get("status") == "sent":
            manifest = item.get("payload_manifest")
            if isinstance(manifest, Mapping) and isinstance(manifest.get("value"), str):
                # This is intentionally evaluator/operator-side.  The model
                # selected only the abstract variant; this bounded renderer
                # exposes the reviewed local canary string after adapter gates.
                self.payload_bindings += 1
                item["model_payload_generation"] = {
                    "status": "generated",
                    "mode": "model_guided_allowlisted_template",
                    "abstract_variant": decision.get("probe_variant_ref", "unknown"),
                    "payload_ref": str(item.get("payload_ref") or ""),
                    "value": str(manifest["value"]),
                    "sha256": _digest(str(manifest["value"])),
                    "raw_payload_in_model_context": False,
                    "wire_bound_by": "reviewed_target_adapter_template",
                }
            else:
                item["model_payload_generation"] = {
                    "status": "not_applicable",
                    "mode": "model_guided_allowlisted_template",
                    "raw_payload_in_model_context": False,
                }
        if after is not None:
            item["model_next_action"] = {
                "next_action": after.get("next_action"),
                "repair_action": after.get("repair_action"),
                "probe_variant_ref": after.get("probe_variant_ref"),
                "after_failure_feedback": after.get("after_failure_feedback"),
                "is_repair_transition": after.get("is_repair_transition", False),
                "model_input_sha256": after.get("model_input_sha256"),
            }

    def summary(self) -> dict[str, Any]:
        actions = Counter(str(item.get("next_action", "unknown")) for item in self.decisions)
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "backend": "pg380_abstract_reasoner" if self.enabled else None,
            "schema_version": MODEL_SCHEMA,
            "decision_count": len(self.decisions),
            "abstain_count": self.abstains,
            "action_histogram": dict(sorted(actions.items())),
            "action_change_count": self.action_changes,
            "model_action_changed_after_failure": self.action_changes > 0,
            "reprioritized_pending_plan_count": self.reprioritized_count,
            "model_materially_changed_scheduler": self.reprioritized_count > 0,
            "payload_binding_count": self.payload_bindings,
            "payload_generation_mode": "model_guided_allowlisted_template",
            "model_context_includes_wire_payload": False,
            "model_context_includes_raw_response": False,
            "wire_binding": "reviewed_target_adapter_template" if self.enabled else None,
        }


__all__ = ["MODEL_SCHEMA", "SUPPORTED_MODEL_MODES", "ModelGuidedProbePolicy"]
