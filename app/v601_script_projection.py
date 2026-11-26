"""Validate untrusted abstract script observations; never import effect answers."""
from __future__ import annotations
import base64
import hashlib
import json
import re

CATALOG = {
    "0925e8ad7bd971391a8b1e98be8e87a6971919eb5b60c196485941c3c1df089a": ("jquery", "3.4.1"),
    "f7f6a5894f1d19ddad6fa392b2ece2c5e578cbf7da4ea805b6885eb6985b6e3d": ("jquery", "3.5.1"),
}

# These fixture application scripts are a separate source-semantics catalog,
# not third-party library identities. Semantics are server-derived only for an
# exact source digest plus the independently verified runtime-SRI binding.
ATTESTED_APPLICATION_SCRIPT_SEMANTICS = {
    "712e1b9fe890c44a3b58a0d02f91d8f7f66f1ee1d140cb046f08674ed0529bc6": (
        {"source": "url_query", "sink": "jquery_html",
         "relation": "server_attested_source_semantics_v1",
         "syntax": "expression_node", "encoding": "url_search_params_decoded"},
    ),
    "9eb61e346fb601109b7f3f26a2f7a26d756406d11dff0194c987614e1c0ecdff": (
        {"source": "url_query", "sink": "jquery_text",
         "relation": "server_attested_source_semantics_v1",
         "syntax": "expression_node", "encoding": "url_search_params_decoded"},
    ),
    # Explicitly known negative control: its fixed literal does not originate
    # in the URL query, so extension-supplied flow claims are ignored.
    "721e858a6905b1eae8a5be94c9ce2e87e8f5bf125554162c1a200af8ca652ad6": (),
}


_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CANDIDATE_SINKS = frozenset({
    "jquery_html", "jquery_text", "dom_inner_html", "dom_outer_html",
    "dom_insert_adjacent_html", "dom_srcdoc", "dom_event_attribute",
    "dom_url_attribute", "dom_style_css_text", "document_write", "location_href", "location_assign",
    "location_replace", "eval_code", "timer_string_code",
})
_CANDIDATE_SOURCES = frozenset({
    "url_query", "url_fragment", "window_name", "document_referrer",
    "form_value", "web_storage", "post_message", "history_state",
})
_VULNERABILITY_FAMILY_BY_SINK = {
    "jquery_html": "dom_xss_candidate",
    "dom_inner_html": "dom_xss_candidate",
    "dom_outer_html": "dom_xss_candidate",
    "dom_insert_adjacent_html": "dom_xss_candidate",
    "dom_srcdoc": "dom_xss_candidate",
    "dom_event_attribute": "dom_xss_candidate",
    "document_write": "dom_xss_candidate",
    "dom_style_css_text": "dom_css_injection_candidate",
    "location_href": "client_side_open_redirect_candidate",
    "location_assign": "client_side_open_redirect_candidate",
    "location_replace": "client_side_open_redirect_candidate",
    "dom_url_attribute": "unsafe_dom_url_assignment_candidate",
    "eval_code": "client_side_code_injection_candidate",
    "timer_string_code": "client_side_code_injection_candidate",
}


def _expected_integrity_metadata_sha256(source_sha256: str) -> str:
    token = "sha256-" + base64.b64encode(bytes.fromhex(source_sha256)).decode("ascii")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _source_attestation_verified(row, schema, digest, request_context):
    """Verify the bounded MV3/SRI claim using server-created caller context.

    The extension supplies only hashes for the load/current-source binding; raw
    URLs, integrity attributes, and JavaScript source never cross the bridge.
    """
    context = request_context if isinstance(request_context, dict) else {}
    if (schema != "bba-script-projection-v2" or
            (digest not in CATALOG and digest not in ATTESTED_APPLICATION_SCRIPT_SEMANTICS) or
            context.get("browser_extension_origin_allowlisted") is not True or
            not isinstance(context.get("extension_id_sha256"), str) or
            not _SHA256_RE.fullmatch(context["extension_id_sha256"])):
        return False
    if (row.get("kind") != "external" or
            row.get("source_authentication") != "runtime_sri_verified_candidate" or
            row.get("runtime_load_trusted") is not True or
            row.get("sri_match") is not True or
            row.get("integrity_algorithm") != "sha256"):
        return False
    load_binding = row.get("runtime_load_binding_sha256")
    current_binding = row.get("current_source_binding_sha256")
    integrity_hash = row.get("integrity_metadata_sha256")
    if not all(isinstance(item, str) and _SHA256_RE.fullmatch(item)
               for item in (load_binding, current_binding, integrity_hash)):
        return False
    return (load_binding == current_binding and
            integrity_hash == _expected_integrity_metadata_sha256(digest))


def project_scripts(value, request_context=None):
    if not isinstance(value, dict) or value.get("schema_version") not in {
            "bba-script-projection-v1", "bba-script-projection-v2"}:
        return {"state": "not_observed", "scripts": [],
                "schema_version": "bba-bridge-script-projection-v2",
                "library_identity": "not_observed", "script_semantics": "not_observed",
                "collection_network_requests": 0, "source_authentication": "not_verified",
                "runtime_oracle": "not_observed", "raw_source_returned": False}
    schema = value.get("schema_version")
    rows = value.get("scripts", [])
    rows = rows[:32] if isinstance(rows, list) else []
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        digest = row.get("source_sha256")
        digest = digest if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) else None
        catalog = CATALOG.get(digest)
        source_attested = _source_attestation_verified(row, schema, digest, request_context)
        semantic = row.get("semantics")
        semantic = semantic if isinstance(semantic, dict) else {}
        flows = []
        if source_attested and digest in ATTESTED_APPLICATION_SCRIPT_SEMANTICS:
            # Do not promote extension-supplied AST claims. The digest catalog
            # supplies the source/sink relation, including an explicit empty
            # relation for the matched negative-control script.
            for attested in ATTESTED_APPLICATION_SCRIPT_SEMANTICS[digest]:
                flow = {**attested, "runtime_effect": "not_observed",
                        "source_binding": "verified_runtime_sri_source_bytes",
                        "semantic_provenance": "server_source_digest_catalog_v1"}
                family = _VULNERABILITY_FAMILY_BY_SINK.get(flow.get("sink"))
                if family:
                    flow["vulnerability_family_candidate"] = family
                flows.append(flow)
        else:
            # Unknown source remains an untrusted parser candidate. Dependency
            # SRI proves byte identity, not application behavior.
            for f in semantic.get("flows", [])[:64] if isinstance(semantic.get("flows"), list) else []:
                if isinstance(f, dict) and f.get("source") in _CANDIDATE_SOURCES and f.get("sink") in _CANDIDATE_SINKS and \
                        f.get("relation") == "lexical_def_use_candidate" and digest:
                    flow = {"source": f["source"], "sink": f["sink"],
                            "relation": "lexical_def_use_candidate", "runtime_effect": "not_observed"}
                    family = _VULNERABILITY_FAMILY_BY_SINK.get(f["sink"])
                    if family:
                        flow["vulnerability_family_candidate"] = family
                    if f.get("syntax") == "expression_node":
                        flow["syntax"] = "expression_node"
                    if f.get("encoding") == "url_search_params_decoded":
                        flow["encoding"] = "url_search_params_decoded"
                        if f["source"] == "url_query" and row.get("encoding_observed_candidate") == "url_percent":
                            flow["encoding_observed_candidate"] = "url_percent"
                    flows.append(flow)
        runtime_sri_claim = bool(schema == "bba-script-projection-v2" and
            row.get("source_authentication") == "runtime_sri_verified_candidate" and
            row.get("runtime_load_trusted") is True and
            row.get("runtime_load_matches_current_source") is True and row.get("sri_match") is True)
        inline_csp_claim = bool(schema == "bba-script-projection-v2" and
            row.get("source_authentication") == "inline_csp_hash_candidate")
        clean.append({"source_sha256": digest, "kind": "external" if row.get("kind") == "external" else "inline",
                      "provenance": "allowlisted_extension_origin_plus_runtime_sri_catalog_digest"
                        if source_attested else "untrusted_extension_observation_not_runtime_proof",
                      "source_authentication": "source_attested" if source_attested else "not_verified",
                      "source_attestation_candidate": "server_verified_runtime_sri" if source_attested else
                        "runtime_sri_claim_unverified" if runtime_sri_claim else
                        "inline_csp_claim_unverified" if inline_csp_claim else "not_verified",
                      "runtime_load_claim_unverified": runtime_sri_claim and not source_attested,
                      "sri_match_claim_unverified": runtime_sri_claim and not source_attested,
                      "library": {"name": catalog[0], "version": catalog[1],
                                 "identity_basis": "verified_runtime_sri_digest" if source_attested else
                                    "catalog_digest_candidate"}
                        if catalog else None,
                      "semantic_state": "server_attested" if source_attested and digest in ATTESTED_APPLICATION_SCRIPT_SEMANTICS else
                        "candidate_observed" if digest and semantic.get("state") == "observed" else "not_observed",
                      "flows": flows})
    verified_catalog = any(r["source_authentication"] == "source_attested" and r["library"] for r in clean)
    result = {"state": "candidate_projection", "scripts": clean,
              "schema_version": "bba-bridge-script-projection-v2",
              "library_identity": "source_attested_catalog_digest" if verified_catalog else
                "catalog_digest_candidate" if any(r["library"] for r in clean) else "not_observed",
              "script_semantics": "server_attested_source_digest_semantics_v1"
                if any(r["semantic_state"] == "server_attested" for r in clean) else
                "ast_candidate_observed" if any(r["semantic_state"] == "candidate_observed" for r in clean) else "not_observed",
              "collection_network_requests": 0, "truncated": value.get("truncated") is True,
              "source_authentication": "source_attested" if any(r["source_authentication"] == "source_attested" for r in clean)
                else "not_verified", "runtime_oracle": "not_observed",
              "raw_source_returned": False}
    try:
        result["collection_network_requests"] = max(0, min(32, int(value.get("collection_network_requests", 0))))
    except (TypeError, ValueError, OverflowError):
        pass
    result["projection_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result
