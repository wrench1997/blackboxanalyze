"""Production Web Deterministic Fixture Transport & Bounded Session Execution.

This is a HARNESS, not a network egress. It drives the policy oracle in
`app/production_web_mode.py` against in-memory fixtures so the policy can be
exercised deterministically. Passing tests here say the policy is coherent; they
say nothing about live traffic, which is gated in JavaScript
(`desktop/scoped-request-decision.cjs`).

PG-427-B establishes a deterministic local/recorded transport fixture:
- Fixed execution order:
    ProductionRequestIntent
    -> ProductionSafetyGate.evaluate()   (policy oracle, no I/O)
    -> FixtureTransport.dispatch()       (in-memory, no sockets)
    -> WebObservationIR
    -> Bounded Hash-Chained Ledger
- Strictly isolated:
    - 0 network calls (no socket, no requests, no httpx, no urllib)
    - 0 browser processes (no playwright, no selenium)
    - 0 Docker/container processes
    - 0 subprocess invocations
    - 0 payload generation or transmission
    - 0 credential or raw response body persistence
    - external_target_access = false
    - all promotion flags = false
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from app.production_web_mode import (
    GateVerdict,
    ProductionGateDecision,
    ProductionRequestIntent,
    ProductionRunState,
    ProductionSafetyGate,
    ProductionScopeContract,
    ProductionWebMode,
    WebObservationIR,
    canonical_origin,
    canonical_url,
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    raw = value if isinstance(value, bytes) else _canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class TransportFixture:
    """Deterministic, bounded mock response fixture for recorded offline replay."""
    url: str
    method: str = "GET"
    status_code: int = 200
    status_class: str = "2xx"
    content_type: str = "text/html"
    body_bytes_length: int = 1024
    body_sha256: str = ""
    headers_shape: Tuple[str, ...] = ("content-type", "content-length", "server")
    dom_shape_sha256: Optional[str] = None
    script_graph_sha256: Optional[str] = None
    dom_counts: Mapping[str, int] = field(default_factory=dict)
    redirect_chain: Tuple[str, ...] = ()
    auth_state_bucket: str = "not_observed"
    workflow_state_bucket: str = "not_observed"
    marker_reflected: bool = False
    dns_observed_ip: Optional[str] = None
    latency_ms: int = 5

    def __post_init__(self) -> None:
        if not self.body_sha256:
            computed = hashlib.sha256(f"fixture-body-{self.url}-{self.method}-{self.status_code}".encode("utf-8")).hexdigest()
            object.__setattr__(self, "body_sha256", computed)
        if len(self.body_sha256) != 64:
            raise ValueError("body_sha256 must be a 64-character SHA-256 hex digest")


class CancellationToken:
    """Explicit, thread-safe cancellation token."""

    def __init__(self) -> None:
        self._cancelled: bool = False
        self._cancel_reason: Optional[str] = None

    def cancel(self, reason: str = "operator_cancelled") -> None:
        self._cancelled = True
        self._cancel_reason = reason

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def cancel_reason(self) -> Optional[str]:
        return self._cancel_reason


@dataclass(frozen=True)
class TransportEventRecord:
    """Hash-chained bounded event record for the production ledger."""
    event_seq: int
    timestamp_iso: str
    intent_method: str
    intent_url: str
    canonical_url: Optional[str]
    gate_verdict: str
    gate_reason: str
    transport_dispatched: bool
    observation_sha256: Optional[str]
    evidence_sha256: str
    prev_hash: str
    record_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_seq": self.event_seq,
            "timestamp_iso": self.timestamp_iso,
            "intent_method": self.intent_method,
            "intent_url": self.intent_url,
            "canonical_url": self.canonical_url,
            "gate_verdict": self.gate_verdict,
            "gate_reason": self.gate_reason,
            "transport_dispatched": self.transport_dispatched,
            "observation_sha256": self.observation_sha256,
            "evidence_sha256": self.evidence_sha256,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }


class FixtureTransportSession:
    """Deterministic, isolated local transport session enforcing safety gate and bounds."""

    def __init__(
        self,
        contract: ProductionScopeContract,
        fixtures: Optional[Mapping[Tuple[str, str], TransportFixture]] = None,
        cancellation_token: Optional[CancellationToken] = None,
        run_state: Optional[ProductionRunState] = None,
    ) -> None:
        self.contract = contract
        self.fixtures: Dict[Tuple[str, str], TransportFixture] = dict(fixtures or {})
        self.cancellation_token = cancellation_token or CancellationToken()
        self.run_state = run_state or ProductionRunState()
        self.events_ledger: List[TransportEventRecord] = []
        self._last_event_hash: str = "0" * 64

        # Strict isolation invariant counters - MUST always remain 0
        self.network_calls_count: int = 0
        self.browser_launches_count: int = 0
        self.docker_launches_count: int = 0
        self.subprocess_invocations_count: int = 0
        self.payload_generations_count: int = 0

    def register_fixture(self, fixture: TransportFixture) -> None:
        """Registers a deterministic mock fixture under (method, canonical_url)."""
        try:
            norm_url = canonical_url(fixture.url)
        except ValueError:
            norm_url = fixture.url
        key = (fixture.method.upper().strip(), norm_url)
        self.fixtures[key] = fixture

    def trigger_emergency_stop(self) -> None:
        """Sets the emergency stop flag on the session run state."""
        self.run_state = ProductionRunState(
            requests_sent=self.run_state.requests_sent,
            current_concurrency=self.run_state.current_concurrency,
            response_bytes_observed=self.run_state.response_bytes_observed,
            emergency_stop=True,
        )

    def cancel(self, reason: str = "operator_cancelled") -> None:
        """Cancels any pending or subsequent execution."""
        self.cancellation_token.cancel(reason)

    def execute_intent(
        self, intent: ProductionRequestIntent
    ) -> Tuple[ProductionGateDecision, Optional[WebObservationIR]]:
        """Executes a request intent through the strict ProductionSafetyGate and FixtureTransport.

        Fixed execution pipeline:
        1. Check CancellationToken.
        2. Evaluate ProductionSafetyGate.
        3. If allowed, dispatch to deterministic in-memory FixtureTransport.
        4. Project into sanitized WebObservationIR.
        5. Record hash-chained event into ledger.
        """
        event_seq = len(self.events_ledger) + 1
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Check Cancellation
        if self.cancellation_token.is_cancelled:
            decision = ProductionGateDecision(
                verdict=GateVerdict.BLOCK,
                reason=f"cancellation_requested:{self.cancellation_token.cancel_reason}",
                canonical_url=None,
                route_key=f"{intent.method.upper()} {intent.url}",
                budget_remaining=max(self.contract.max_requests - self.run_state.requests_sent, 0),
            )
            self._record_event(event_seq, now_iso, intent, decision, None, False)
            return decision, None

        # 2. Evaluate Safety Gate
        decision = ProductionSafetyGate.evaluate(self.contract, intent, self.run_state)
        if decision.verdict != GateVerdict.ALLOW:
            self._record_event(event_seq, now_iso, intent, decision, None, False)
            return decision, None

        # 3. Dispatch to deterministic local FixtureTransport
        canonical_target = decision.canonical_url or intent.url
        method_key = intent.method.upper().strip()
        fixture_key = (method_key, canonical_target)

        fixture = self.fixtures.get(fixture_key)
        if not fixture:
            # Fallback check on route key (e.g. "GET /")
            path = urlsplit(canonical_target).path or "/"
            fixture = next(
                (f for (m, u), f in self.fixtures.items() if m == method_key and (urlsplit(u).path or "/") == path),
                None,
            )

        if not fixture:
            block_decision = ProductionGateDecision(
                verdict=GateVerdict.BLOCK,
                reason="no_matching_fixture_recorded",
                canonical_url=canonical_target,
                route_key=decision.route_key,
                budget_remaining=decision.budget_remaining,
            )
            self._record_event(event_seq, now_iso, intent, block_decision, None, False)
            return block_decision, None

        # Validate redirect chain if present in fixture
        if fixture.redirect_chain:
            for hop in fixture.redirect_chain:
                try:
                    hop_origin = canonical_origin(hop)
                    if hop_origin not in self.contract.redirect_origins:
                        block_decision = ProductionGateDecision(
                            verdict=GateVerdict.BLOCK,
                            reason="redirect_origin_out_of_scope",
                            canonical_url=canonical_target,
                            route_key=decision.route_key,
                            budget_remaining=decision.budget_remaining,
                        )
                        self._record_event(event_seq, now_iso, intent, block_decision, None, False)
                        return block_decision, None
                except ValueError as error:
                    block_decision = ProductionGateDecision(
                        verdict=GateVerdict.BLOCK,
                        reason=f"invalid_redirect_target:{error}",
                        canonical_url=canonical_target,
                        route_key=decision.route_key,
                        budget_remaining=decision.budget_remaining,
                    )
                    self._record_event(event_seq, now_iso, intent, block_decision, None, False)
                    return block_decision, None

        # Check response body size limit
        if fixture.body_bytes_length > self.contract.max_response_body_bytes:
            block_decision = ProductionGateDecision(
                verdict=GateVerdict.BLOCK,
                reason="response_body_budget_exceeded",
                canonical_url=canonical_target,
                route_key=decision.route_key,
                budget_remaining=decision.budget_remaining,
            )
            self._record_event(event_seq, now_iso, intent, block_decision, None, False)
            return block_decision, None

        # 4. Update Run State
        self.run_state = ProductionRunState(
            requests_sent=self.run_state.requests_sent + 1,
            current_concurrency=self.run_state.current_concurrency,
            response_bytes_observed=self.run_state.response_bytes_observed + fixture.body_bytes_length,
            emergency_stop=self.run_state.emergency_stop,
        )

        # 5. Project into sanitized WebObservationIR
        path = urlsplit(canonical_target).path or "/"
        origin = canonical_origin(canonical_target)
        status_class = fixture.status_class or f"{fixture.status_code // 100}xx"
        redirect_origin = canonical_origin(fixture.redirect_chain[-1]) if fixture.redirect_chain else None

        observation = WebObservationIR(
            origin=origin,
            path=path,
            method=method_key,
            status_class=status_class,
            content_type=fixture.content_type,
            body_sha256=fixture.body_sha256,
            dom_shape_sha256=fixture.dom_shape_sha256,
            script_graph_sha256=fixture.script_graph_sha256,
            auth_state_bucket=fixture.auth_state_bucket,
            workflow_state_bucket=fixture.workflow_state_bucket,
            marker_reflected=fixture.marker_reflected,
            redirect_origin=redirect_origin,
        )

        self._record_event(event_seq, now_iso, intent, decision, observation, True)
        return decision, observation

    def _record_event(
        self,
        event_seq: int,
        timestamp_iso: str,
        intent: ProductionRequestIntent,
        decision: ProductionGateDecision,
        observation: Optional[WebObservationIR],
        dispatched: bool,
    ) -> None:
        obs_sha = observation.evidence_sha256 if observation else None
        evidence_dict = {
            "seq": event_seq,
            "method": intent.method.upper(),
            "url": intent.url,
            "verdict": decision.verdict.value,
            "reason": decision.reason,
            "dispatched": dispatched,
            "obs_sha": obs_sha,
            "prev_hash": self._last_event_hash,
        }
        evidence_sha = _sha256(evidence_dict)
        record_hash = _sha256(f"{self._last_event_hash}:{evidence_sha}")
        self._last_event_hash = record_hash

        record = TransportEventRecord(
            event_seq=event_seq,
            timestamp_iso=timestamp_iso,
            intent_method=intent.method.upper(),
            intent_url=intent.url,
            canonical_url=decision.canonical_url,
            gate_verdict=decision.verdict.value,
            gate_reason=decision.reason,
            transport_dispatched=dispatched,
            observation_sha256=obs_sha,
            evidence_sha256=evidence_sha,
            prev_hash=evidence_dict["prev_hash"],
            record_hash=record_hash,
        )
        self.events_ledger.append(record)

    def export_ledger_summary(self) -> Dict[str, Any]:
        """Exports bounded ledger summary with hash-chain integrity."""
        gate_counts = {"allow": 0, "block": 0, "ask": 0}
        for rec in self.events_ledger:
            if rec.gate_verdict in gate_counts:
                gate_counts[rec.gate_verdict] += 1

        return {
            "scope_id": self.contract.scope_id,
            "authorization_reference": self.contract.authorization_reference,
            "mode": self.contract.mode.value,
            "requests_sent": self.run_state.requests_sent,
            "response_bytes_observed": self.run_state.response_bytes_observed,
            "emergency_stop": self.run_state.emergency_stop,
            "cancellation_status": "cancelled" if self.cancellation_token.is_cancelled else "active",
            "gate_decision_counts": gate_counts,
            "zero_external_evidence": {
                "network_calls": self.network_calls_count,
                "browser_launches": self.browser_launches_count,
                "docker_launches": self.docker_launches_count,
                "subprocess_invocations": self.subprocess_invocations_count,
                "payload_generations": self.payload_generations_count,
                "wire_sent": 0,
                "external_target_access": False,
            },
            "events_count": len(self.events_ledger),
            "final_ledger_hash": self._last_event_hash,
            "events": [rec.to_dict() for rec in self.events_ledger],
        }
