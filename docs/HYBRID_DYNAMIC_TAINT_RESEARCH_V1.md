# Dynamic taint bridge for whitebox and blackbox investigation

**Status:** architecture research proposal only. No dynamic taint instrumentation or runtime evidence is implemented by this document. The existing runtime-lineage v1 contract remains authoritative: coordinate overlap never proves value continuity.

## Why this is a separate lane

The current repository can bind a browser request to a selected local route and actual ASGI handler, and the repository analyzer can emit source-bound static candidates. The static analyzer explicitly reports partial coverage and limits path semantics to directed DFG parameter/return edges. A route or handler match therefore narrows the investigation, but it cannot show whether a particular request value reached a static sink.

The research question is narrower and testable: in an explicitly authorized disposable fixture, can a language-specific runtime adapter observe an opaque provenance tag moving from one selected request parameter through supported operations to a sink, then bind that observation to a version-matched static CPG candidate? This would be evidence about one instrumented execution. It would not prove all inputs, all paths, business impact, or a general website vulnerability.

## Proposed four-layer evidence

Keep these records separate and join them only after independent validation:

1. **Static candidate:** an ordered source-to-sink path with exact selected file hashes, CPG node and edge references, parser/analysis coverage, unresolved call counts, and explicit partial/truncation state.
2. **Request and dispatch:** the current task-bound browser/request observation and the fixture's actual handler-dispatch receipt. This identifies the request run; it does not supply the request value or prove taint.
3. **Dynamic provenance trace:** an allowlisted runtime adapter creates a cryptographically random, single-run provenance label when it observes the selected input at the declared source boundary. It follows that label only through operations the adapter can instrument and emits bounded event kinds, source/operation/sink coordinates, input/output label references, branch-arm categories, and loss counters. It never serializes values, locals, ordinary hashes of values, response bodies, or evaluator labels.
4. **Independent coverage and effect:** a separate verifier checks the predeclared instrumentation manifest, loaded hooks, run start/end, event ordering and loss counters. A different evaluator records a typed effect receipt for the same fresh role. Neither receipt enters the model context.

The provenance label is not derived from a value. It exists only for one task, run and role, is unusable across runs, and is destroyed after evaluation. If the runtime cannot attach and propagate it without changing relevant program behavior, or cannot distinguish two values without recording them, the adapter must return `unsupported` or `incomplete`.

## Join and report semantics

The join requires the same task, authorization grant, frozen source/dependency selection, build/deployment identity, request observation, fresh reset, role, exact source hashes, and complete base-to-audit event history. Dynamic coordinates must map unambiguously to CPG nodes in that exact snapshot; path names or matching line numbers alone are insufficient. The independently verified instrumentation manifest must cover the declared source, supported propagation operations, and sink hooks.

The strongest v1 proposal output is `dynamic_taint_tag_propagation_observed` for a single complete run, with the exact operation subset and coverage limitations. It must not produce `value_flow=confirmed`, prove absence of a path, establish sanitizer correctness, upgrade a static candidate to a vulnerability, or replace the independent effect oracle. A complete trace with no tag at a sink means only that the tag was not observed at that sink within the declared instrumentation scope for that run. Any uninstrumented operation, async context loss, truncation, dropped event, stale build, or unverified hook makes the result `incomplete`.

The Agent may receive a sanitized candidate summary and the fact that a local run is incomplete or observed. It must not receive the provenance label itself, the oracle's expected role, the raw request, the trace's evaluator-only join keys, or a hidden label that would reveal the answer. The evaluator owns role mappings and typed expectations.

## Mandatory local fixture controls

Every role gets an independent fresh fixture process/container, browser context where applicable, reset identity and one-use observation ID. Before interpreting any run, compare instrumentation-on behavior with the same fixture and input class under instrumentation-off controls; unexplained behavior drift blocks the adapter.

| Case | Expected trace behavior | Required conclusion |
| --- | --- | --- |
| Candidate reaches sink | Tag observed from declared source through mapped supported operations to mapped sink | One-run dynamic tag propagation observed; effect remains oracle-owned |
| Same handler, sink unused | Handler dispatch exists; complete instrumented trace has no sink tag | No tag observed at declared sink for this run; not a general safety claim |
| Decoy parameter or unused value | Request is received but selected value never reaches the candidate source | No source association; do not infer from request shape alone |
| Constant reaches sink | Sink event exists without the selected source tag | Reject source-to-sink propagation claim |
| Unrelated guard | Guard executes outside the static path or without the source tag | Do not attach it as a mitigation for the candidate |
| Repair | New source/build hash and fresh run | Bind separately; compare only against the repaired snapshot |
| Unsupported transform or async callback | Missing propagation support or request context | `incomplete`, never a negative result |
| Hook disabled, dropped event or tampered manifest | Independent verifier fails | Reject the run; no absence inference |
| Cross-task, role, reset, replay or version | Receipt binding differs | Reject as mismatch/replay |
| Privacy audit | Serialized events, reports and model input inspected | No values, locals, raw bodies, ordinary value hashes, secrets or evaluator answers |

Positive, reference, matched-negative and repair outcomes remain evaluator-side and separately fresh. Candidate, reference and negative must all be exercised by the independent oracle when the existing contract requires them; a fixture's typed effect is not model accuracy.

## Research sequence and stop conditions

1. Finish and independently review the current coordinate producer/verifier contract. Do not mix coordinate evidence with taint-tag propagation.
2. Inventory existing language adapters and choose one small disposable local fixture whose source, CPG path, route mapping and sink are unambiguous. Record instrumentation semantics and known blind spots before running it.
3. Build a no-network adapter/verifier prototype and negative controls first. Reject values or locals at the serialization boundary; verify run, task, role and source-hash binding; include unsupported and event-loss cases.
4. Run candidate/reference/matched-negative/repair with fresh local fixture instances only after the no-network contracts pass. Independently verify hooks and compare instrumented/off behavior. Keep every failure as incomplete or diagnostic.
5. Consider another language/runtime only as a separate adapter with its own manifest, coverage and controls. No result transfers between adapters.

This proposal does not authorize public targets, arbitrary network probes, model training, long-term memory, payload promotion, or vulnerability claims. It does not change any existing hard gate or claim that dynamic taint research is needed to finish the current product architecture.
