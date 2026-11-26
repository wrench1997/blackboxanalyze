"""Single-request, Python fixture-only coordinate producer and coverage supervisor."""
from __future__ import annotations

import hashlib
import inspect
import os
import sys
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Mapping

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .runtime_lineage_contract import (
    COVERAGE_SCHEMA, MANIFEST_SCHEMA, MAX_COVERAGE_EVENTS, MAX_TRACE_EVENTS,
    TRACE_SCHEMA, _code_sha256, _file_ref, _signature, digest, python_runtime_sha256,
    verify_request_token, verify_signed,
)

_ACTIVE_BINDING: ContextVar[dict | None] = ContextVar("bba_runtime_lineage_binding", default=None)


def _source_hashes(manifest: dict, runtime_paths: Mapping[str, Path]) -> bool:
    expected = {row["file_ref"]: row["file_sha256"] for row in manifest.get("file_bindings", [])}
    if set(expected) != set(runtime_paths):
        return False
    try:
        return all(hashlib.sha256(Path(runtime_paths[ref]).read_bytes()).hexdigest() == value
            for ref, value in expected.items())
    except OSError:
        return False


def _token_matches_manifest(token_body: dict, manifest: dict) -> bool:
    fields = ("task_id", "base_revision", "selection_sha256", "fixture_sha256",
        "dependency_selection_sha256", "build_sha256", "deployment_sha256",
        "authorization_sha256")
    return (token_body.get("manifest_sha256") == manifest.get("manifest_sha256") and
        all(token_body.get(name) == manifest.get(name) for name in fields))


class PythonCoordinateProducer:
    """Collect only selected Python file/line hits; never inspect locals or values."""

    def __init__(self, manifest_receipt: dict, *, manifest_public_keys: Mapping[str, Ed25519PublicKey],
            runtime_paths: Mapping[str, Path], private_key: Ed25519PrivateKey, signer_key_id: str,
            correlation_public_keys: Mapping[str, Ed25519PublicKey], clock=time.time,
            max_events: int = MAX_TRACE_EVENTS):
        manifest = verify_signed(manifest_receipt, manifest_public_keys, MANIFEST_SCHEMA)
        if (manifest is None or not _source_hashes(manifest, runtime_paths) or
                manifest.get("python_runtime_sha256") != python_runtime_sha256() or
                not isinstance(private_key, Ed25519PrivateKey) or not signer_key_id or
                signer_key_id == manifest_receipt.get("signer_key_id") or
                type(max_events) is not int or not 1 <= max_events <= MAX_TRACE_EVENTS):
            raise ValueError("runtime_lineage_producer_configuration_invalid")
        self.manifest_receipt = manifest_receipt
        self.manifest = manifest
        self.runtime_paths = dict(runtime_paths)
        self.private_key = private_key
        self.signer_key_id = signer_key_id
        self.correlation_public_keys = correlation_public_keys
        self.clock = clock
        self.max_events = max_events
        self._used_observations: set[str] = set()
        self._used = False

    def capture(self, token: str, action: Callable[[], object], *,
            event_sequence: int, now: int | None = None) -> tuple[object | None, dict]:
        if self._used:
            raise ValueError("runtime_lineage_producer_role_already_used")
        if sys.gettrace() is not None:
            raise ValueError("runtime_lineage_existing_trace_hook_rejected")
        if type(event_sequence) is not int or event_sequence <= self.manifest["base_revision"]:
            raise ValueError("runtime_lineage_event_sequence_invalid")
        binding = verify_request_token(token, self.correlation_public_keys,
            now=int(self.clock()) if now is None else now)
        if (not _token_matches_manifest(binding, self.manifest) or
                binding.get("signer_key_id") == self.signer_key_id):
            raise ValueError("runtime_lineage_request_binding_mismatch")
        observation = binding["observation_ref"]
        if observation in self._used_observations:
            raise ValueError("runtime_lineage_observation_replay")
        self._used_observations.add(observation)
        self._used = True

        points_by_file_line: dict[tuple[str, int], list[dict]] = {}
        candidate_scope_code_hashes = {}
        for scope in self.manifest["scope_bindings"].values():
            candidate_scope_code_hashes.setdefault(scope["file_ref"], set()).add(scope["code_sha256"])
        for point in self.manifest["candidate_nodes"]:
            for line in range(point["line"], point["end_line"] + 1):
                points_by_file_line.setdefault((point["file_ref"], line), []).append(point)
        for points in points_by_file_line.values():
            points.sort(key=lambda item: item["index"])
        file_ref_by_path = {os.path.normcase(str(path.resolve())): ref
            for ref, path in self.runtime_paths.items()}
        events = []
        seen_nodes = set()
        loaded_module_code_sha256 = {}
        code_hash_cache = {}
        dropped = 0
        thread_id = threading.get_ident()
        previous_binding = _ACTIVE_BINDING.set(binding)
        started = int(self.clock())
        source_hashes_before = _source_hashes(self.manifest, self.runtime_paths)
        trace_hook_installed = False
        trace_hook_survived_action = False
        action_failure_code = None

        def trace(frame, event, _arg):
            nonlocal dropped
            try:
                if threading.get_ident() != thread_id:
                    dropped += 1
                    return trace
                if event not in {"call", "line"}:
                    return trace
                filename = frame.f_code.co_filename
                normalized = os.path.normcase(str(Path(filename).resolve(strict=True)))
            except (OSError, RuntimeError, TypeError, ValueError):
                return trace
            file_ref = file_ref_by_path.get(normalized)
            if file_ref is None:
                return trace
            code_hash = code_hash_cache.get(frame.f_code)
            if code_hash is None:
                code_hash = _code_sha256(frame.f_code)
                code_hash_cache[frame.f_code] = code_hash
            if event == "call" and frame.f_code.co_name == "<module>":
                previous = loaded_module_code_sha256.get(file_ref)
                if previous is not None and previous != code_hash:
                    loaded_module_code_sha256[file_ref] = "mismatch"
                else:
                    loaded_module_code_sha256[file_ref] = code_hash
            # Candidate nodes are inside functions. A module-level ``def`` line
            # is declaration execution, not execution of that function body.
            if frame.f_code.co_name == "<module>":
                return trace
            if code_hash not in candidate_scope_code_hashes.get(file_ref, set()):
                return trace
            line = frame.f_code.co_firstlineno if event == "call" else frame.f_lineno
            for point in points_by_file_line.get((file_ref, line), []):
                if point["node_ref"] in seen_nodes:
                    continue
                seen_nodes.add(point["node_ref"])
                if len(events) >= self.max_events:
                    dropped += 1
                    continue
                events.append({"trace_sequence": len(events) + 1,
                    "node_index": point["index"], "node_ref": point["node_ref"],
                    "node_role": point["node_role"], "file_ref": file_ref,
                    "file_sha256": point["file_sha256"], "code_sha256": code_hash, "line": line,
                    "event_kind": "function_entry" if event == "call" else "line_hit"})
            return trace

        result = None
        action_completed = False
        try:
            sys.settrace(trace)
            trace_hook_installed = sys.gettrace() is trace
            result = action()
            if inspect.isawaitable(result):
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                result = None
                action_failure_code = "awaitable_action_rejected"
            else:
                action_completed = True
        except Exception:
            action_completed = False
            action_failure_code = "fixture_action_exception"
        finally:
            trace_hook_survived_action = sys.gettrace() is trace
            sys.settrace(None)
            _ACTIVE_BINDING.reset(previous_binding)
        finished = int(self.clock())
        source_hashes_after = _source_hashes(self.manifest, self.runtime_paths)
        truncated = dropped > 0
        body = {"schema": TRACE_SCHEMA, "task_id": binding["task_id"],
            "base_revision": binding["base_revision"], "event_sequence": event_sequence,
            "event_revision": event_sequence, "event_type": "runtime_lineage_trace",
            "selection_sha256": binding["selection_sha256"],
            "manifest_sha256": binding["manifest_sha256"],
            "python_runtime_sha256": binding["python_runtime_sha256"],
            "fixture_sha256": binding["fixture_sha256"], "build_sha256": binding["build_sha256"],
            "deployment_sha256": binding["deployment_sha256"],
            "authorization_sha256": binding["authorization_sha256"],
            "dependency_selection_sha256": binding["dependency_selection_sha256"],
            "run_ref": binding["run_ref"], "role_ref": binding["role_ref"],
            "reset_ref": binding["reset_ref"], "observation_ref": binding["observation_ref"],
            "nonce_sha256": binding["nonce_sha256"],
            "correlation_token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
            "started_at": started, "finished_at": finished,
            "trace_hook_installed": trace_hook_installed,
            "trace_hook_survived_action": trace_hook_survived_action,
            "source_hashes_match_before": source_hashes_before,
            "source_hashes_match_after": source_hashes_after,
            "action_completed": action_completed, "action_failure_code": action_failure_code,
            "trace_event_count": len(events),
            "events_dropped": dropped, "truncated": truncated,
            "events": events, "loaded_module_code_sha256": loaded_module_code_sha256,
            "value_fields_recorded": False,
            "coverage_claim": "not_established_by_producer"}
        return result, _signature(body, self.private_key, self.signer_key_id)


class PythonCallCoverageSupervisor:
    """Process-local second channel observing function entries only.

    This channel is not an independent trust domain. It is suitable only for
    diagnostics on a source-attested, single-thread disposable fixture.
    """

    def __init__(self, manifest_receipt: dict, *, manifest_public_keys: Mapping[str, Ed25519PublicKey],
            runtime_paths: Mapping[str, Path], private_key: Ed25519PrivateKey,
            signer_key_id: str, correlation_public_keys: Mapping[str, Ed25519PublicKey],
            clock=time.time, max_events: int = MAX_COVERAGE_EVENTS):
        manifest = verify_signed(manifest_receipt, manifest_public_keys, MANIFEST_SCHEMA)
        if (manifest is None or not _source_hashes(manifest, runtime_paths) or
                not isinstance(private_key, Ed25519PrivateKey) or not signer_key_id or
                signer_key_id == manifest_receipt.get("signer_key_id") or
                type(max_events) is not int or not 1 <= max_events <= MAX_COVERAGE_EVENTS):
            raise ValueError("runtime_lineage_supervisor_configuration_invalid")
        self.manifest_receipt = manifest_receipt
        self.manifest = manifest
        self.runtime_paths = dict(runtime_paths)
        self.private_key = private_key
        self.signer_key_id = signer_key_id
        self.correlation_public_keys = correlation_public_keys
        self.clock = clock
        self.max_events = max_events
        self._used_observations: set[str] = set()
        self._used = False

    def capture(self, token: str, producer: PythonCoordinateProducer, action: Callable[[], object], *,
            coverage_event_sequence: int, trace_event_sequence: int,
            now: int | None = None) -> tuple[object | None, dict, dict]:
        if self._used:
            raise ValueError("runtime_lineage_supervisor_role_already_used")
        if sys.getprofile() is not None:
            raise ValueError("runtime_lineage_existing_profile_hook_rejected")
        if (producer.manifest.get("manifest_sha256") != self.manifest.get("manifest_sha256") or
                producer.signer_key_id == self.signer_key_id or
                self.signer_key_id == self.manifest_receipt.get("signer_key_id") or
                type(coverage_event_sequence) is not int or
                coverage_event_sequence <= trace_event_sequence):
            raise ValueError("runtime_lineage_supervisor_binding_invalid")
        binding = verify_request_token(token, self.correlation_public_keys,
            now=int(self.clock()) if now is None else now)
        if (not _token_matches_manifest(binding, self.manifest) or
                binding.get("signer_key_id") in {self.signer_key_id, producer.signer_key_id}):
            raise ValueError("runtime_lineage_supervisor_request_mismatch")
        if binding["observation_ref"] in self._used_observations:
            raise ValueError("runtime_lineage_supervisor_observation_replay")
        self._used_observations.add(binding["observation_ref"])
        self._used = True
        started = int(self.clock())
        thread_id = threading.get_ident()
        thread_ids_before = sorted(thread.ident for thread in threading.enumerate() if thread.ident is not None)
        file_ref_by_path = {os.path.normcase(str(path.resolve())): ref
            for ref, path in self.runtime_paths.items()}
        scopes = self.manifest["scope_bindings"]
        scopes_by_file = {}
        for scope_ref, row in scopes.items():
            scopes_by_file.setdefault(row["file_ref"], set()).add(scope_ref)
        events = []
        dropped = 0
        profile_code_hash_cache = {}
        thread_start_calls = 0
        original_thread_start = threading.Thread.start

        def guarded_thread_start(thread, *args, **kwargs):
            nonlocal thread_start_calls
            thread_start_calls += 1
            return original_thread_start(thread, *args, **kwargs)

        def profile(frame, event, _arg):
            nonlocal dropped
            try:
                active = _ACTIVE_BINDING.get()
                if active is None or active.get("observation_ref") != binding["observation_ref"]:
                    return profile
                if threading.get_ident() != thread_id:
                    dropped += 1
                    return profile
                if event != "call":
                    return profile
                normalized = os.path.normcase(str(Path(frame.f_code.co_filename).resolve(strict=True)))
            except (OSError, RuntimeError, TypeError, ValueError):
                return profile
            file_ref = file_ref_by_path.get(normalized)
            if file_ref is None:
                return profile
            scope_ref = digest(["python_scope_v1", file_ref,
                frame.f_code.co_firstlineno, frame.f_code.co_name])
            if scope_ref not in scopes_by_file.get(file_ref, set()):
                return profile
            code_hash = profile_code_hash_cache.get(frame.f_code)
            if code_hash is None:
                code_hash = _code_sha256(frame.f_code)
                profile_code_hash_cache[frame.f_code] = code_hash
            if len(events) >= self.max_events:
                dropped += 1
                return profile
            events.append({"profile_sequence": len(events) + 1,
                "scope_ref": scope_ref, "file_ref": file_ref,
                "file_sha256": next(row["file_sha256"] for row in self.manifest["file_bindings"]
                    if row["file_ref"] == file_ref), "code_sha256": code_hash,
                "event_kind": "python_function_call"})
            return profile

        if not _source_hashes(self.manifest, self.runtime_paths):
            raise ValueError("runtime_lineage_source_changed_before_start")
        action_result = None
        trace_receipt = None
        profile_installed = False
        profile_still_installed = False
        thread_creation_monitor_intact = False
        threading.Thread.start = guarded_thread_start
        try:
            sys.setprofile(profile)
            profile_installed = sys.getprofile() is profile
            action_result, trace_receipt = producer.capture(token, action,
                event_sequence=trace_event_sequence, now=now)
            profile_still_installed = sys.getprofile() is profile
        finally:
            sys.setprofile(None)
            thread_creation_monitor_intact = threading.Thread.start is guarded_thread_start
            threading.Thread.start = original_thread_start
        finished = int(self.clock())
        thread_ids_after = sorted(thread.ident for thread in threading.enumerate() if thread.ident is not None)
        source_hashes_match_after = _source_hashes(self.manifest, self.runtime_paths)
        coverage_truncated = dropped > 0
        trace_body = trace_receipt.get("body", {})
        expected_module_code = {row["file_ref"]: row["module_code_sha256"]
            for row in self.manifest["file_bindings"]}
        loaded_module_code_hashes_match = trace_body.get("loaded_module_code_sha256") == expected_module_code
        body = {"schema": COVERAGE_SCHEMA, "task_id": binding["task_id"],
            "base_revision": binding["base_revision"],
            "event_sequence": coverage_event_sequence, "event_revision": coverage_event_sequence,
            "event_type": "runtime_lineage_coverage",
            "selection_sha256": binding["selection_sha256"],
            "manifest_sha256": binding["manifest_sha256"], "fixture_sha256": binding["fixture_sha256"],
            "python_runtime_sha256": binding["python_runtime_sha256"],
            "build_sha256": binding["build_sha256"], "deployment_sha256": binding["deployment_sha256"],
            "authorization_sha256": binding["authorization_sha256"],
            "dependency_selection_sha256": binding["dependency_selection_sha256"],
            "run_ref": binding["run_ref"], "role_ref": binding["role_ref"],
            "reset_ref": binding["reset_ref"], "observation_ref": binding["observation_ref"],
            "nonce_sha256": binding["nonce_sha256"],
            "trace_receipt_sha256": digest(trace_receipt),
            "started_at": started, "finished_at": finished,
            "run_started_marker": True, "run_finished_marker": True,
            "profile_hook_installed": profile_installed,
            "profile_hook_survived_action": profile_still_installed,
            "single_request_thread_scope": thread_ids_before == thread_ids_after,
            "thread_creation_monitor": "threading.Thread.start_v1",
            "thread_start_calls": thread_start_calls,
            "thread_creation_monitor_intact": thread_creation_monitor_intact,
            "thread_scope_complete": False,
            "source_hashes_match_before": True,
            "source_hashes_match_after": source_hashes_match_after,
            "loaded_module_code_hashes_match": loaded_module_code_hashes_match,
            "expected_scope_refs": self.manifest["expected_scope_refs"],
            "observed_scope_refs": sorted({row["scope_ref"] for row in events}),
            "profile_event_count": len(events), "events_dropped": dropped,
            "truncated": coverage_truncated, "events": events,
            "coverage_method": "process_local_sys_setprofile_function_entry_second_channel_v3",
            "coverage_scope": "python_function_entry_only_same_thread_only",
            "trust_scope": "distinct_callback_and_signing_key_same_process_not_independent_trust_domain",
            "loaded_code_origin": "source_compiled_module_code_hash_match" if loaded_module_code_hashes_match
                else "not_established"}
        return action_result, trace_receipt, _signature(body, self.private_key, self.signer_key_id)


__all__ = ["PythonCallCoverageSupervisor", "PythonCoordinateProducer"]
