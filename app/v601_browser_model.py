"""Versioned partial browser-token inference, guarded from actionable outputs.

No dataset rows/target tokens/fixture labels are used to create model inputs.
Missing runtime observations remain missing outside this legacy vocabulary.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "artifacts/pg384-binding-composition-a800/pg375_seed_38101.pt"
EXPECTED_SHA = "8fa769c3dbc91c1a803733ac56e038847e29f5477655c7e6d5077cb7ab879b4d"
_LOCK = threading.RLock()
_STATE = None


def tokenize(surface, routes):
    tokens, observed = ["[CTX_BOS]"], {}
    methods = {r.get("method") for r in routes}
    if len(methods) == 1 and next(iter(methods)) in {"GET", "POST"}:
        observed["method"] = next(iter(methods)).lower()
    candidate_projection = surface.get("script_projection", {})
    projection = candidate_projection if isinstance(candidate_projection, dict) and \
        candidate_projection.get("schema_version") == "bba-bridge-script-projection-v2" else {}
    rows = projection.get("scripts", [])
    rows = rows[:32] if isinstance(rows, list) else []
    candidate_flows = [f for row in rows if isinstance(row, dict) and isinstance(row.get("flows"), list)
                       for f in row["flows"] if isinstance(f, dict)]
    # Candidate AST claims remain visible in the diagnostic projection, but
    # only server-attested source bytes may become checkpoint input features.
    source_attested = projection.get("source_authentication") == "source_attested"
    trusted_flows = [f for row in rows if isinstance(row, dict) and
                     row.get("source_authentication") == "source_attested" and
                     row.get("source_attestation_candidate") == "server_verified_runtime_sri" and
                     isinstance(row.get("flows"), list)
                     for f in row["flows"] if isinstance(f, dict) and
                     f.get("source_binding") == "verified_runtime_sri_source_bytes"] if source_attested else []
    flows = trusted_flows
    sinks = {f["sink"] for f in flows}
    if len(sinks) == 1:
        observed["surface_context"] = "html_dom" if "jquery_html" in sinks else "html_text"
        observed["surface_family"] = "document_markup"  # syntax domain, not vulnerability family
        observed["parameter_role"] = "query_text"
    encodings = {f.get("encoding_observed_candidate") for f in flows}
    if len(encodings) == 1 and next(iter(encodings)) == "url_percent":
        observed["encoding_observed"] = "url_percent"
    syntax = {f.get("syntax") for f in flows}
    if len(syntax) == 1 and next(iter(syntax)) == "expression_node":
        observed["surface_syntax_observed"] = "expression_node"
    if projection and projection.get("runtime_oracle", "not_observed") == "not_observed":
        observed["belief_state"] = "uncertain"
    for axis, value in observed.items():
        tokens.append(f"surface_{axis}={value}")
    tokens.append("[CTX_EOS]")
    required = {"method", "surface_context", "surface_family", "parameter_role", "encoding_observed",
                "filter_state", "filter_class", "surface_syntax_observed", "surface_shape_observed",
                "response_shape_observed", "history_action", "belief_state", "step_budget"}
    # Do not encode invisible encoding chains, marker effects, or history as defaults.
    missing = sorted(required - observed.keys())
    return {"schema_version": "bba-pg384-browser-adapter-v3", "tokens": tokens,
            "observed_axes": sorted(required & observed.keys()),
            "missing_axes": missing, "complete_input": not missing,
            "input_provenance": "server_verified_source_attested_projection" if trusted_flows else
                "candidate_projection_no_authenticated_semantics",
            "candidate_flow_count": len(candidate_flows),
            "trusted_flow_count": len(trusted_flows),
            "source_authentication": projection.get("source_authentication", "not_verified"),
            "runtime_oracle": "not_observed"}


def _load():
    global _STATE
    if _STATE is not None:
        return _STATE
    import torch
    from app.pg295_causal_moe import CausalMoEConfig
    from scripts.run_pg375_composed_rule_ir_candidate import ComposedRuleIRModel
    digest = hashlib.sha256()
    with CHECKPOINT.open('rb') as stream:
        for part in iter(lambda: stream.read(1048576), b''):
            digest.update(part)
    if digest.hexdigest() != EXPECTED_SHA:
        raise ValueError("checkpoint_hash_mismatch")
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    cfg = CausalMoEConfig(**saved["config"])
    with torch.device("meta"):
        model = ComposedRuleIRModel(vocab_size=len(saved["vocabulary"]), config=cfg,
            slot_classes=saved["slot_classes"], slot_decoder_layers=saved.get("slot_decoder_layers", 2),
            slot_decoder_heads=saved.get("slot_decoder_heads", cfg.n_heads))
    model.load_state_dict(saved["model_state"], strict=True, assign=True)
    model.eval()
    torch.set_num_threads(2)
    _STATE = (model, saved["vocabulary"], saved["slot_classes"], cfg.max_length)
    return _STATE


def infer(surface, routes, selector):
    contract = tokenize(surface, routes)
    result = {"adapter": contract, "checkpoint_status": "not_loaded", "forward_passes": 0,
              "actionable": False, "effective_action": "ask", "effective_safe_to_send": False,
              "finding_status": "not_evaluated", "model_prediction_is_candidate": True}
    if selector != "pg384-browser-v1" or os.getenv("V601_BROWSER_MODEL") != "1":
        result["reason"] = "explicit_model_selection_and_runtime_flag_required"
        return result
    if len(contract["tokens"]) <= 2:
        result["reason"] = "no_supported_observation_tokens"
        return result
    with _LOCK:
        import torch
        model, vocabulary, classes, max_length = _load()
        unknown = [t for t in contract["tokens"] if t not in vocabulary]
        if unknown or len(contract["tokens"]) > max_length:
            result["reason"] = "input_vocabulary_or_capacity_mismatch"
            result["unknown_token_count"] = len(unknown)
            return result
        ids = torch.tensor([[vocabulary[t] for t in contract["tokens"]]], dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.bool)
        with torch.inference_mode():
            out = model(ids, mask, decode_composition=True)["composition"]
        if not all(torch.isfinite(v).all() for v in out.values()):
            raise ValueError("nonfinite_model_output")
        decoded = {slot: next(value for value, index in classes[slot].items()
                            if index == logits.argmax(-1).item()) for slot, logits in out.items()}
    result.update(checkpoint_status="loaded_cpu", checkpoint_sha256=EXPECTED_SHA,
                  forward_passes=1, advisory_slots=decoded,
                  context_sha256=hashlib.sha256(json.dumps(contract["tokens"]).encode()).hexdigest(),
                  reason="missing_runtime_axes_and_source_attestation_guard")
    # Even an advisory safe_to_send prediction never becomes executable permission.
    return result
