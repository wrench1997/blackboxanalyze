# Hybrid runtime lineage contract v1

**Status:** v4 fixture-only research prototype and contract. Runtime lineage receipts now use additive task-store sidecars and a separate read-only verifier subprocess. This remains evaluation-only: it is not connected to model context, training, or product findings.  
**Scope:** explicitly authorized, disposable loopback fixtures. This contract does not authorize arbitrary URL access, production code execution, model training, or promotion.

## Research question

Can one request's black-box observation be associated with a repository-bound static source-to-sink candidate and corroborating execution coordinates, while preserving the distinction between coordinate execution and runtime value flow?

The answer must be composed from four separately verified records:

1. A static candidate path bound to an immutable source selection and exact file hashes.
2. A signed, per-request runtime coordinate trace from an allowlisted local fixture.
3. A separately signed, process-local function-entry coverage receipt for its explicitly limited scope.
4. An evaluator-only typed effect-oracle receipt bound to the same fresh role/run.

No record can substitute for another. In particular, route dispatch to a handler is not sink execution, static path existence is not runtime execution, and matching source/call/sink coordinates do not prove that a value traveled between them.

## Existing assets and gaps

- `app/runtime_route_dispatch_tracer.py` verifies a short-lived signed browser correlation token, task/origin/method/path binding, loopback client scope, one-use observation ID, selected source-file hash, and actual ASGI route handler. It signs a handler-dispatch receipt without reading request or response bodies. It does not instrument inner source/call/guard/sink coordinates.
- `app/repository_whitebox.py` emits ordered CPG path candidates with file references and source/sink coordinates; `app/repository_evidence_projection.py` binds candidate references to task, source selection, and source event. Those are static candidate coordinates.
- `app/joined_evidence_binding.py` binds build/deployment attestation to a bounded runtime event window. Its runtime references are digests of existing browser events, not per-request program execution lineage.
- `app/audit_independent_oracle.py` evaluates signed fresh browser observations and matched candidate/reference/negative/ASK controls. Its verdict is evaluator-side evidence and is not a model detection result.
- `app/pg348_dynamic_runtime.py` sets `typed_effect_confirmed` from the `probe_variant` label. That is a useful synthetic state/effect harness, but it does not execute an observed source-to-sink value path and must not be used as lineage evidence.
- `scripts/audit_v601_chrome_fixture.js` reports static source/sink candidates with `runtime_effect: not_observed`; the surrounding E2E composes that audit with a separate oracle but does not create a dynamic source-to-sink trace.

The v3 fixture producer supplies a same-request coordinate trace. The v4 prototype binds signed manifests and receipts to the existing task/event store through additive sidecar tables, writes digest-only public audit events, consumes nonce digests transactionally, and lets a separate verifier subprocess load persisted evidence through a read-only SQLite connection. The producer's `sys.settrace` and `sys.setprofile` channels still run in the fixture process and share its trust boundary. The verifier subprocess runs on the same host and OS account and reads private receipt rows from the same database; it is neither an independent OS trust domain nor an OS-level confidentiality boundary. Current authorization liveness and independent current fixture/build/deployment attestations are not available, so a coordinate match remains diagnostic and the overall verifier state is `incomplete`. Product reports must retain `runtime_lineage: not_established`.

## Contract sketch

A future evaluator run consists of four distinct, fresh roles: `candidate`, `reference`, `matched_negative`, and `repair`. The role-to-oracle mapping and expected outcomes stay evaluator-side. Each role gets a new disposable fixture instance/container/process and reset ID, plus a new browser context when a browser is in scope, and a single-use request observation ID. Never share mutable state between roles.

### Static candidate reference

Required fields:

- `task_id`, source event sequence, `selection_sha256`, and exact candidate snapshot identity;
- `candidate_ref`, `candidate_digest`, `evidence_kind=ordered_cpg_path`;
- ordered `candidate_nodes`, each bound to a `file_ref`, file SHA-256, source coordinate, candidate function scope, stable code-object fingerprint, and CPG node reference;
- ordered edge references from the same candidate and snapshot;
- explicit completeness/omitted counts.

The candidate's source event must be at or before the frozen run base. At that base, the auditor revalidates that the same source selection and candidate are still current. A missing node, hash, coordinate, ordered edge, or completeness field makes the candidate `incomplete`; do not reconstruct it from route labels or nearby source text.

### Per-request runtime trace receipt

The fixture-only Python producer, not the model or browser page, issues a signed receipt containing:

- schema/version, `task_id`, frozen `base_revision`, source/dependency selection hashes, authorization-scope/grant fingerprint, fixture/build/deployment hashes, Python runtime fingerprint, signed instrumentation-manifest hash, signer key ID;
- opaque `run_ref`, evaluator-only `role_ref`, `reset_ref`, and `observation_ref` (all unique within their lifetime);
- loopback target binding, issued/expiry time, nonce digest, and a one-use replay guard;
- ordered candidate-coordinate hits with monotonically increasing request-local `trace_sequence`, event kind (`function_entry` or `line_hit`), selected `file_ref`, exact file hash, stable code-object fingerprint, source line, and mapped CPG node reference;
- per-receipt task-store `event_sequence` and verifier-projected `event_revision`, plus aggregate event count, dropped-event count, truncation flag, and the source/runtime manifest. The v4 implementation stores full signed receipts in private sidecar rows and appends only receipt digests and sequence metadata to the public task event stream.

Events must not contain frame locals, request values, response text/body, raw URL/query, cookies, credentials, or evaluator answers. Do not persist even an ordinary hash of a low-entropy request value. If a future taint experiment needs equality correlation, it requires a separate, ephemeral keyed token with a secret destroyed after the role; equality alone still does not prove causality.

The recorder may emit a branch-arm category, but not a predicate value. Asynchronous work that loses the request context, unsupported modules, a source-hash mismatch, an incomplete coverage manifest, or any dropped/truncated event makes the trace `incomplete`, not a negative result.

### Process-local coverage corroboration

The v3 manifest binds selected file hashes, a Python runtime fingerprint, compiled module and candidate-function code-object fingerprints, and the exact fixture/build identity. At run time, the coordinate hook records module code-object hashes and each observed candidate function's code hash; the second callback records Python function-entry events only. The verifier checks those fingerprints, lifecycle markers, sequence/count/drop/truncation fields, source hashes, and receipt digests.

This does **not** establish independent coverage. Both callbacks execute in the same process; `sys.setprofile` observes function entry only and runs on the thread where it is installed. The fixture monitor rejects `threading.Thread.start` calls, but does not prove the absence of `_thread.start_new_thread`, multiprocessing, native-created threads, or malicious hook manipulation. Accordingly `thread_scope_complete=false` is explicit, and the receipt labels the evidence `same_process_not_independent_trust_domain`. The v4 verifier runs separately, but it verifies persisted evidence rather than independently observing fixture execution. Positive ordered coordinate observations can be reported as fixture diagnostics; a missing sink under this thread-limited scope remains `incomplete`, never a negative or safe result.

### Task revision model

Task revision changes as source, dependency, nonce, trace, coverage, and oracle evidence is appended, so equal revision numbers across all records are neither required nor expected. Freeze `base_revision` immediately before the run, after source/dependency selections and the manifest are bound. The task store records actual monotonically ordered `event_sequence` values; the loader maps each sequence to the verifier's event revision because the existing audit event schema has no separate revision column. Coordinate order uses the distinct request-local `trace_sequence`. At audit time record `current_revision` and prove the available event suffix from the frozen base through that revision is contiguous and classifiable. The loader rechecks persisted source selection, candidate, dependency, manifest, nonce, and receipt links. Current authorization liveness and independent current fixture/build/deployment attestations are still unavailable; these gaps force `incomplete` even when persisted hashes match. A missing page, sequence gap, inconsistent revision, or unclassified intervening event also yields `incomplete`.

### Current authorization and runtime freshness attestation — next implementation gate

This section is a design requirement; the v4 prototype does not implement these attestations. A task event replay proves what was recorded, not that authorization was live or that the same fixture/build/deployment actually ran. To close that gap, issue two signed attestations before freezing `base_revision`, then append lifecycle/status receipts from an authority outside the fixture process:

1. **Authorization-scope attestation:** bind `task_id`, an opaque grant reference, the authorized local fixture identity, allowed method/route references, request and time budgets, network boundary, issuer key ID, validity interval, and revocation sequence. Store only scope digests and opaque references; never copy bearer secrets or credentials into events, receipts, model context, or reports. The grant must be issued from an explicit user authorization event and its signing key must not be available to the fixture, model, or task-store writer.
2. **Runtime-instance attestation:** bind a unique fixture/container/process instance, exact source/build/dependency/runtime digests, reset generation, and measured network/port/mount policy. A launcher or container supervisor outside the fixture process signs the observed start and teardown lifecycle. Attestations bind the executable image/materialization actually launched, not only a source path or caller-supplied digest.
3. **Run-time freshness check:** bind both attestation digests and the run/observation refs before the first request. The post-run receipt records monotonic start/end values tied to a host boot epoch, the authorization revocation sequence observed, the runtime instance identity, and teardown/reset outcome. The verifier checks that authorization covered the full run interval, that no revocation was effective during it, that the measured deployment identity did not change, and that required teardown completed. A later revocation does not retroactively invalidate an earlier run unless its effective time covers that run.

The signature trust roots and accepted signer roles must be verifier configuration, never selected by the manifest. Keep authorization and runtime-attestation keys outside the fixture and task database. If the attester shares the fixture process, or the same writable account can replace both its key and evidence, label the result `self_attested`; it cannot satisfy the independent freshness gate. A same-host supervisor can attest against a compromised fixture/container while still remaining vulnerable to host-administrator compromise; report that threat boundary explicitly. Use a distinct restricted OS identity and ACL-protected signing material if the intended threat model includes the task-store account. Freshness policy and maximum age must be versioned and precommitted in the manifest, not relaxed after observing a failed run.

Missing signer, unknown key, expired scope, stale status, effective revocation during the run, changed image/source/runtime digest, absent lifecycle transition, or unverifiable teardown returns `freshness_state=unknown|stale` and overall `incomplete`; it never becomes a negative result. Even a `freshness_state=verified` result only establishes authorization/environment freshness. It does not upgrade coordinate overlap into value-flow evidence, resolve thread/process coverage gaps, or open training/promotion gates.

Report axes must remain explicit and non-overlapping: receipt/signature and contiguous-history integrity, task-store-to-sidecar binding, authorization freshness, runtime-instance freshness, and coordinate observation. In the v4 worker, `task_event_snapshot_freshness` is currently derived only from `store_checks`; it is not proof that the full revision window or signed receipt join passed. Consumers must use the top-level `state` and `freshness_status` for their stated scopes and must not promote this subfield into an overall pass. Before product consumption, either rename it to `task_store_binding_status` or make the stronger claim contingent on the verifier's proven revision window and complete signed join. Any one failed or unavailable axis keeps the overall result `incomplete` or `mismatch`.

### Evaluator-only effect receipt

The local test evaluator signs a typed effect verdict and binds it to `task_id`, `base_revision`, `role_ref`, `run_ref`, `reset_ref`, `observation_ref`, source/dependency/runtime/fixture/build identity, reset-attestation digest, runtime receipt digest, and coverage receipt digest. The full signed receipt remains in the private sidecar; the public audit event contains a digest. The audit also records the oracle event's own event sequence/revision and final `current_revision`. Expected labels and detailed answers remain evaluator-only. In the prototype these reset and teardown fields are signed test-harness assertions, not an external independent reset attestation.

## Join rules and output vocabulary

The task-store registration path binds a signed manifest to the exact current task revision, latest source/dependency events, source selection, and one complete ordered CPG candidate. Nonce consumption takes a task-row write lock and atomically appends a digest-only task event plus a globally unique nonce-use row; replay and concurrent duplicate consumption fail closed. Trace, coverage, and oracle receipts are sequence-checked and persisted with digest-only public events in one transaction. The verifier subprocess opens the task database read-only, checks signatures and the persisted event/sidecar links, and does not receive private signing keys. This is a process boundary only: the same OS account can read the sidecar database. The verifier rejects unless the candidate, receipts, task history, and protected persisted hashes agree. Missing current external freshness attestations still force `incomplete`; stale snapshots, cross-task/role/run links, replay, duplicate sequence, tampering, or incomplete history produce `mismatch`/`incomplete`.

When every required candidate coordinate is mapped to a source-compiled code-object fingerprint and observed in order in a complete trace, report only:

- `coordinate_relation: ordered_runtime_coordinates_overlap_static_candidate`
- `execution_basis: ordered_coordinate_sequence_only`
- `value_continuity: not_established`
- `effect_oracle: <typed evaluator verdict>`

This relation means that the fixture request visited those source coordinates, in code objects matching the frozen source compilation, in that order. It does not establish that every static CPG edge executed, data dependence, guard semantics, sanitization behavior, or a vulnerability. If a sink coordinate is absent under the current-thread-only coverage scope, report `incomplete`; do not claim the code is unreachable or safe.

The initial v1 evaluator must never emit `value_flow=confirmed`. A future value-continuity experiment would need separately reviewed taint provenance and negative controls; it cannot be inferred from line order, common values, a shared handler, an oracle result, or a model score.

## Required control matrix before implementation can qualify

| Case | Runtime evidence | Oracle expectation | Required evaluator behavior |
| --- | --- | --- | --- |
| Candidate | source, resolved cross-file call, candidate guard arm if present, and sink coordinates in order; one fresh run | typed effect present | coordinate relation may match; value continuity remains not established |
| Same handler, sink not reached | same loopback handler; sink function scope not observed by the current-thread-only profile hook | no effect | `incomplete`; reject the coordinate join and do not infer sink absence from handler dispatch |
| Unrelated guard | a guard coordinate executes but is not a node/edge in the candidate path | no effect or independently typed neutral result | do not attach the guard to the candidate path |
| Blinded different-value pair | two evaluator-controlled values are not serialized; coordinates may be identical | independently measured per run | never infer value flow/equality from coordinate overlap |
| Repair | new source/build hash; repaired route is freshly reset | no typed effect | bind only to repaired snapshot; if the sink still executes, coordinates alone cannot claim the repair cut dataflow |
| Cross-task/role/replay | otherwise valid receipt replayed under another task, role, or observation | not applicable | reject as mismatch/replay; no association |
| Cross-version/stale snapshot | runtime file or build hash differs from static candidate | not applicable | incomplete/mismatch; never join by path name alone |
| Revision increments from run evidence | event rows advance task revision after frozen prerequisites | typed verdict is bound to the same run | accept distinct event revisions only if base-to-current history is contiguous and protected fingerprints are unchanged |
| Intervening snapshot/auth/deployment change | protected selection, grant, build, deployment, or manifest changes after base | not applicable | invalidate as `mismatch`/`incomplete` |
| Missing/expired/revoked authorization | grant is absent, stale, or revoked before run completion | not applicable | `freshness_state=unknown|stale`; overall `incomplete`, do not send |
| Changed runtime instance or missing teardown | build/runtime/network identity differs or lifecycle receipt is absent | not applicable | `incomplete`; never join by task metadata alone |
| Self-declared coverage only | process-local profiler receipt or start/end marker is missing | not applicable | `incomplete`; no negative inference |
| Missing coverage or dropped event | trace omits a required coverage/dropped/truncation field | not applicable | `incomplete`; no negative inference |
| Tampered signature / duplicate sequence | invalid signature, reused nonce, or repeated event sequence | not applicable | reject receipt |
| Privacy | serialized trace/report/model context inspected | not applicable | no raw input/output values, frame locals, oracle answer, or credentials present |

All roles require fresh reset and candidate/reference/negative/repair separation. Negative violation must remain zero. A fixture effect does not change model accuracy, production vulnerability status, training eligibility, or long-term memory/payload-catalog gates.

## Feasibility and implementation sequence

The backend ASGI tracer demonstrates a secure pattern for route dispatch. The v3 Python fixture producer adds value-free coordinate events and code-object fingerprints, but its coverage channels are process-local and cannot qualify absence. A separate verifier process now checks durable task-store evidence; it does not independently observe coverage or provide an OS-level trust boundary. A stronger coverage design would require isolated credentials/database access and an enforced policy against unsupported thread/process creation. Applicable route-dispatch/browser-observation joins, current authorization liveness, and independent current fixture/build/deployment attestations remain open.

A Python line/opcode tracer and a JavaScript/Chromium breakpoint tracer have different coverage and mapping risks. Do not claim one adapter's evidence transfers to the other. Start with the smallest source-attested fixture whose static CPG path has an unambiguous cross-file mapping. Avoid changing the current request/model context or granting the model instrumentation access. Keep oracle records and role labels outside model inputs.

Implemented files: `app/runtime_lineage_contract.py`, `app/runtime_lineage_producer.py`, `app/runtime_lineage_verifier.py`, `app/runtime_lineage_task_store.py`, `app/runtime_lineage_verifier_worker.py`, and additive migration `alembic/versions/005_runtime_lineage_receipt_store.py`. Focused tests are in `tests/test_runtime_lineage_fixture.py` and `tests/test_runtime_lineage_task_store.py`. The local regression covers persisted source/dependency/candidate binding, a same-token two-process nonce race, digest-only public events with private receipt sidecars, coordinate-positive and sink-missing/incomplete outcomes, verifier execution after persistence, restart/replay rejection, and an additive migration against a v4-schema snapshot. The most recent combined run reported 8 passed. These are local engineering checks, not independent trust-domain, current-authorization, complete-coverage, model-accuracy, or vulnerability evidence. Next safe step: obtain independently attestable authorization/build/deployment freshness and decide whether a separate OS trust boundary is required; retain `incomplete` for absence claims and keep all promotion gates closed.
