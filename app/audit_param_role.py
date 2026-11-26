"""Bounded parameter-role projection for probe reports.

The product mainline is "which parameter is the interesting one", but the active-probe
report only ever said which *lane* ran (SQL GET / SQL POST) -- it had no parameter
information at all.  The parameter names are already inside the signed browser
observation (`query_field_names`), so nothing new has to be measured; what was missing
is a way to surface them **without** persisting raw names.

Two rules this module exists to enforce:

1. **Raw names never leave.**  A name becomes one of a small closed set of roles
   (`pg331-parameter-role-v1`, eight values) plus a count.  The raw string is dropped at
   the projection boundary, so a report can say "one `query_term`" without carrying `q`.
2. **A role is a name-shape guess, not a semantic fact.**  `csrf_token` looking like an
   anti-CSRF field is not evidence that it *is* one; the classifier is a heuristic over
   the name, and every projection carries that limitation explicitly.  A role is never a
   finding, never an oracle result, and never authorisation to send anything.

Placement (query vs form) is recorded separately because it changes what a probe can
reach: the same name in `?q=` and in a form body go through different parsing and
different encoders -- the collection-layer work in this repository measured that
difference directly.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

#: Mirrors ``research/improvement_rules.json`` -> ``parameter_role_taxonomy`` (v1).  Kept
#: as a tuple so a drift is visible: the rules file is append-only and this list may only
#: grow, never be reordered or trimmed.
PARAMETER_ROLES: tuple[str, ...] = (
    "identifier",
    "query_term",
    "submit_control",
    "anti_csrf",
    "destination",
    "account_identifier",
    "hidden_field",
    "named_field",
)

#: The taxonomy's declared fallback.  A name that matches nothing lands here, and the
#: projection says so rather than guessing a more interesting role.
UNKNOWN_ROLE = "named_field"

# Shape token -> role. The capture reduces a control name to one of these tokens before it
# leaves the page, so this is the only place a name-shaped signal can re-enter the role
# vocabulary. Kept deliberately coarse: a token says "this looked like a snake_case
# identifier", not "this is a user id".
_ROLE_FOR_SHAPE: dict[str, str] = {
    "short": "named_field",
    "word": "named_field",
    "snake_words": "named_field",
    "camel_words": "named_field",
    "with_digits": "named_field",
    "empty": UNKNOWN_ROLE,
}

PLACEMENTS: tuple[str, ...] = ("query", "form", "path", "json", "unknown")

TAXONOMY_VERSION = "pg331-parameter-role-v1"
CLASSIFICATION_BASIS = "parameter_name_shape_heuristic_v1"

#: How much of an evidence digest is shown as a pointer.  Enough to find the receipt in the
#: report's own lists, short of copying a whole digest into every projection.
EVIDENCE_PREFIX_CHARS = 12

#: Name-shape evidence, ordered: the first matching family wins.  Deliberately crude and
#: deliberately visible -- these are spellings, not semantics.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anti_csrf", re.compile(r"(?:^|[_\-.])csrf|csrftoken|xssi|authenticity_token|"
                             r"requestverificationtoken|(?:^|[_\-.])nonce|^_?csrf", re.I)),
    ("submit_control", re.compile(r"^(?:submit|action|go|ok|send|login|search_?button|btn\w*)$",
                                  re.I)),
    ("destination", re.compile(r"^(?:url|uri|next|return\w*|redirect\w*|dest\w*|target|"
                               r"continue|back|callback)$", re.I)),
    ("account_identifier", re.compile(r"^(?:user|acct|account|customer|member|owner|login)"
                                      r"(?:name)?(?:$|[_\-.].*)", re.I)),
    ("identifier", re.compile(r"^(?:id|uuid|guid|key|pk|ref|number|num|index|"
                              r".*[_\-.](?:id|uuid|guid|key|pk|ref|number|num))$", re.I)),
    ("query_term", re.compile(r"^(?:q|query|search|term|keyword\w*|find|filter|name|"
                              r"title|note|message|text|comment|body)\w*$", re.I)),
)

#: A hidden field in HTML is declared by the template, not by the name.  This runs *after*
#: the specific rules so that `_csrf` keeps its more informative `anti_csrf` role instead
#: of being flattened into "hidden"; only names with no better reading land here.
_HIDDEN = re.compile(r"^_|^hidden", re.I)


def declared_roles_without_fallback() -> tuple[str, ...]:
    """The seven substantive roles (everything except the declared fallback)."""
    return tuple(role for role in PARAMETER_ROLES if role != UNKNOWN_ROLE)


def classify_param_role(name: Any, *, placement: str = "unknown") -> str:
    """Map one observed parameter name onto a bounded role.

    The name itself is not retained anywhere.  `placement` only refines the fallback:
    a path segment cannot be a form control, and saying so keeps the fallback honest.
    """
    if not isinstance(name, str) or not name.strip():
        return UNKNOWN_ROLE
    if placement not in PLACEMENTS:
        raise ValueError("parameter_placement_invalid")
    stripped = name.strip()
    for role, pattern in _RULES:
        if pattern.search(stripped):
            return role
    if _HIDDEN.match(stripped) and placement in ("query", "form"):
        return "hidden_field"
    return UNKNOWN_ROLE


def project_parameters(names: Iterable[Any], *, placement: str) -> dict[str, Any]:
    """Project observed names into a raw-free role summary.

    Returns counts and roles only.  `raw_names_included` is a literal ``False`` so a
    consumer cannot read the projection as if it still held the names.
    """
    if placement not in PLACEMENTS:
        raise ValueError("parameter_placement_invalid")
    observed = [name for name in names if isinstance(name, str) and name.strip()]
    counts: dict[str, int] = {}
    for name in observed:
        role = classify_param_role(name, placement=placement)
        counts[role] = counts.get(role, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "classification_basis": CLASSIFICATION_BASIS,
        "placement": placement,
        "parameter_count": len(observed),
        "distinct_role_count": len(ordered),
        "roles": [role for role, _count in ordered],
        "role_counts": {role: count for role, count in ordered},
        # A role is a spelling heuristic.  This projection never claims to have read the
        # template, the handler, or the semantics of the value.
        "role_is_heuristic_not_semantic_proof": True,
        "raw_names_included": False,
        "finding_authority": False,
    }


def project_from_observation(
    observation: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Derive the projection from one already-verified browser observation.

    Returns ``(projection, unavailable_reason)``.

    The transport's request identity currently exposes ``query_field_names`` only: the
    url-encoded POST body is represented by its byte length and digest, deliberately
    without its field names.  So a POST lane yields ``(None, "form_field_names_not_projected")``
    rather than a fabricated empty role set -- "the names were never recorded" is a
    different fact from "there are no parameters", and the report has to keep them apart.
    """
    if not isinstance(observation, Mapping):
        return None, "observation_missing"
    query = observation.get("query_field_names")
    form = observation.get("form_field_names")
    method = observation.get("method")
    if isinstance(method, str) and method.upper() == "POST":
        if isinstance(form, list) and form:
            return project_parameters(form, placement="form"), None
        if isinstance(query, list) and query:
            # A POST that also carries query parameters: report the query side and keep
            # the placement honest rather than folding it into the form projection.
            return project_parameters(query, placement="query"), None
        return None, "form_field_names_not_projected"
    if isinstance(query, list):
        return project_parameters(query, placement="query"), None
    return None, "query_field_names_not_projected"


def summarize_projections(projections: Iterable[Mapping[str, Any]],
                          unavailable_reasons: Iterable[str] = ()) -> dict[str, Any]:
    """Merge per-action projections into one bounded report-level summary."""
    usable = [row for row in projections if isinstance(row, Mapping)]
    reasons: dict[str, int] = {}
    for reason in unavailable_reasons:
        if isinstance(reason, str) and reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    roles: dict[str, int] = {}
    placements: dict[str, int] = {}
    total = 0
    for row in usable:
        placement = row.get("placement")
        if isinstance(placement, str):
            placements[placement] = placements.get(placement, 0) + 1
        counts = row.get("role_counts")
        if isinstance(counts, Mapping):
            for role, count in counts.items():
                if isinstance(role, str) and type(count) is int and count > 0:
                    roles[role] = roles.get(role, 0) + count
                    total += count
    ordered = sorted(roles.items(), key=lambda item: (-item[1], item[0]))
    # `partial` is the honest middle state: some actions yielded roles, others did not.
    if usable and reasons:
        state = "partial"
    elif usable:
        state = "observed"
    else:
        state = "not_observed"
    return {
        "schema": "bba-task-parameter-roles-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "classification_basis": CLASSIFICATION_BASIS,
        "state": state,
        "projected_observation_count": len(usable),
        "unprojected_observation_count": sum(reasons.values()),
        "unprojected_reasons": dict(sorted(reasons.items())),
        "parameter_count": total,
        "placements": dict(sorted(placements.items())),
        "roles": [role for role, _count in ordered],
        "role_counts": {role: count for role, count in ordered},
        "role_is_heuristic_not_semantic_proof": True,
        "raw_names_included": False,
        "finding_authority": False,
        "limit": (
            "Roles come from the observed parameter names' shape, not from the template, "
            "the handler or the value's meaning. A role is not a finding, not an oracle "
            "result, and not permission to send anything."
        ),
    }


#: Sink families a page review can name.  Same closed set the structured report already
#: validates static candidates against; re-stated here so this module cannot silently
#: accept a widened set if that one grows.
INJECTION_SURFACES: tuple[str, ...] = (
    "dom_markup_write",
    "prototype_member_write",
    "prototype_set_operation",
    # A form that sends user-controlled fields somewhere is an injection surface in its
    # own right, and it is the one a page review can see without running anything. The
    # three families above come from reading script source; this one comes from reading
    # the DOM. Keeping it in the same closed set means the report has one vocabulary for
    # "where input can leave the page", instead of a script half and a form half that a
    # reader has to reconcile.
    "form_submission",
)

INJECTION_SURFACE_LABELS: dict[str, str] = {
    "dom_markup_write": "DOM 标记写入",
    "prototype_member_write": "原型成员写入",
    "prototype_set_operation": "setPrototypeOf 操作",
    "form_submission": "表单提交",
}

SINK_PROJECTION_SCHEMA = "bba-task-injection-surfaces-v1"


def project_injection_surfaces(candidates: Iterable[Any]) -> dict[str, Any]:
    """Project *where page code writes*, from already-validated static candidates.

    The mainline question is "which parameter", but a parameter alone does not say what
    it could reach.  That second half is only answerable as a **separate fact**: the page
    review names sink families in its own source.  Folding the two into one row would
    assert a parameter→sink dataflow that nothing here measured, so this projection keeps
    them apart and says so in the payload:

    * ``linkage_to_parameters`` is always ``not_established``;
    * ``runtime_effect`` is always ``not_evaluated``;
    * ``finding_authority`` is always ``False``.

    Counts are per sink family, never per call site: a count of lines would look like
    precision this projection does not have.  Nothing raw is carried -- no names, no
    source text, no coordinates.
    """
    counts: dict[str, int] = {}
    total = 0
    seen: set[tuple] = set()
    for row in candidates:
        if not isinstance(row, Mapping):
            continue
        # Only accept rows that already carry the static-candidate contract.  A row
        # without it is not a sink observation, it is an unclassified object.
        if (row.get("status") != "static_candidate_only"
                or row.get("runtime_effect") != "not_evaluated"
                or row.get("finding_claim") is not False):
            continue
        sink = row.get("sink_category")
        if not isinstance(sink, str) or sink not in INJECTION_SURFACES:
            continue
        # Count *sites*, not projections.  The same inline script is reported under both
        # the document path and its synthesized `/__dom__/inline-script/N.js` path, so
        # counting rows would report a single write site as "×2" -- a precision this
        # projection does not have.  Identity is the source bytes plus the coordinates.
        site = (
            row.get("source_sha256"),
            row.get("source_line"),
            row.get("source_column"),
            sink,
            row.get("sink_line"),
            row.get("sink_column"),
            row.get("relation"),
        )
        if site in seen:
            continue
        seen.add(site)
        counts[sink] = counts.get(sink, 0) + 1
        total += 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "schema": SINK_PROJECTION_SCHEMA,
        "state": "observed" if total else "not_observed",
        "surface_count": total,
        "surfaces": [surface for surface, _count in ordered],
        "surface_counts": {surface: count for surface, count in ordered},
        "evidence_basis": "static_source_review_of_delivered_page_scripts_and_dom_forms",
        "runtime_effect": "not_evaluated",
        # The sentence this field exists to prevent: "parameter X is written into sink Y".
        "linkage_to_parameters": "not_established",
        "raw_source_included": False,
        "finding_authority": False,
        "limit": (
            "Sink families are named by a static review of the page's own scripts. They "
            "do not show which value reaches them, do not identify a parameter, and do not "
            "establish runtime effect. No link to the parameter classes above is claimed."
        ),
    }


def project_injection_surfaces_from_source_projection(
    source_projection: Any,
) -> dict[str, Any]:
    """Project injection surfaces straight from a persisted page-source projection.

    Both readers of "where does the page write" start here: the task report (from its
    analysis evidence) and the DeepSeek task context (from the same projection over the
    same events).  They must not each re-derive the static candidates, because a second
    copy of that rule would silently disagree with the first and the disagreement would
    look like the report contradicting what the model was told.
    """
    from .audit_structured_report import static_source_candidates

    source = source_projection if isinstance(source_projection, Mapping) else {}
    candidates = list(static_source_candidates({"source": source}))
    candidates.extend(_form_submission_candidates(source))
    return project_injection_surfaces(candidates)


def _form_submission_candidates(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Name the forms a page review actually saw as injection surfaces.

    Why this exists: `static_source_candidates` reads script source only, so a page whose
    input handling is a plain `<form method=post>` reported `surface_count: 0` no matter
    how many forms it had. Measured on books.toscrape.com: 21 forms, 20 controls, and
    `injection_surfaces.state` was still `not_observed`.

    What this does NOT claim: which field reaches which handler, whether the target
    validates anything, or that the form is exploitable. It says a form exists, how many
    controls it carries, and where it points -- the same three facts the capture recorded.
    The payload keeps `runtime_effect: not_evaluated` and `finding_claim: False`, so this
    cannot be read as a finding.

    Only forms the capture actually inventoried count. `form_topology.state` is
    `count_only` when the collector saw a form count but no per-form detail; in that case
    there is nothing to name and this returns nothing rather than inventing rows from a
    number.
    """
    captures = source.get("captures")
    if not isinstance(captures, list):
        return []
    rows: list[dict[str, Any]] = []
    for capture in captures:
        if not isinstance(capture, Mapping):
            continue
        topology = capture.get("form_topology")
        if not isinstance(topology, Mapping) or topology.get("state") != "observed":
            continue
        forms = topology.get("forms")
        if not isinstance(forms, list):
            continue
        for form in forms:
            if not isinstance(form, Mapping):
                continue
            form_id = form.get("form_id")
            if not isinstance(form_id, str) or not form_id:
                continue
            # Identity is the form's own receipt id plus the facts that decide what it can
            # reach. Two forms with the same id in different captures are different sites.
            rows.append({
                "sink_category": "form_submission",
                "status": "static_candidate_only",
                "runtime_effect": "not_evaluated",
                "finding_claim": False,
                "source_sha256": capture.get("input_sha256"),
                "source_line": 0,
                "source_column": 0,
                "sink_line": 0,
                "sink_column": 0,
                "relation": "%s/%s/%s" % (
                    form.get("method_class", "not_observed"),
                    form.get("action_relation", "not_observed"),
                    form.get("enctype_class", "not_observed")),
                "form_id": form_id,
                "control_count": form.get("control_count", 0),
            })
    return rows


def project_injection_surfaces_from_analysis(analysis: Any) -> dict[str, Any]:
    """Same projection, given a full analysis evidence object (report side)."""
    source = analysis.get("source") if isinstance(analysis, Mapping) else None
    return project_injection_surfaces_from_source_projection(source)


def project_from_form_topology(analysis: Any) -> tuple[dict[str, Any], list[str]]:
    """Derive parameter roles from the forms a page review actually inventoried.

    Why this exists: `parameter_roles` was `not_observed` on every site, because the only
    derivation read HTTP observations (`query_field_names` / `form_field_names`) and a
    static page review produces neither. A page with 21 forms and 20 named controls
    reported `parameter_count: 0` -- true about the requests, misleading about the page.

    What this reads: the control-name *shapes* the capture recorded
    (`form_topology.forms[].control_name_shapes`). Shapes, not names: the capture reduces
    each name to a token like `snake_words` or `short` before it leaves the page, so this
    projection can classify a role without the report ever carrying a field name.

    What this does NOT claim: that any of these fields is ever submitted, that the form is
    reachable, or that a value reaches a sink. `placement` is `form` because that is where
    the control lives, and `role_is_heuristic_not_semantic_proof` stays true.

    Returns ``(projection, unavailable_reasons)`` so the caller can keep "no forms seen"
    and "forms seen but no names recorded" apart.
    """
    source = analysis.get("source") if isinstance(analysis, Mapping) else None
    captures = source.get("captures") if isinstance(source, Mapping) else None
    if not isinstance(captures, list):
        return summarize_projections([]), ["source_projection_missing"]
    projections: list[Mapping[str, Any]] = []
    reasons: list[str] = []
    forms_seen = 0
    names_seen = 0
    for capture in captures:
        if not isinstance(capture, Mapping):
            continue
        topology = capture.get("form_topology")
        if not isinstance(topology, Mapping) or topology.get("state") != "observed":
            continue
        forms = topology.get("forms")
        if not isinstance(forms, list):
            continue
        for form in forms:
            if not isinstance(form, Mapping):
                continue
            forms_seen += 1
            shapes = form.get("control_name_shapes")
            if not isinstance(shapes, list) or not shapes:
                continue
            names_seen += len(shapes)
            # A shape token is not a name, so `classify_param_role` cannot read it
            # directly. Map the token back onto the role vocabulary here instead of
            # inventing a second classifier: the tokens were chosen to preserve exactly
            # the signals `_RULES` keys on (word boundaries, digits, length).
            counts: dict[str, int] = {}
            for shape in shapes:
                if not isinstance(shape, str):
                    continue
                role = _ROLE_FOR_SHAPE.get(shape)
                if role is None:
                    role = UNKNOWN_ROLE
                counts[role] = counts.get(role, 0) + 1
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            projections.append({
                "taxonomy_version": TAXONOMY_VERSION,
                "classification_basis": "control_name_shape_heuristic_v1",
                "placement": "form",
                "parameter_count": sum(counts.values()),
                "distinct_role_count": len(ordered),
                "roles": [role for role, _c in ordered],
                "role_counts": dict(ordered),
                "role_is_heuristic_not_semantic_proof": True,
                "raw_names_included": False,
                "finding_authority": False,
            })
    if forms_seen and not names_seen:
        reasons.append("form_control_names_not_recorded")
    return summarize_projections(projections, reasons), reasons


def project_observations(
    observations: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report-level projection over a sequence of already-verified observations."""
    projections: list[Mapping[str, Any]] = []
    reasons: list[str] = []
    for observation in observations:
        projection, reason = project_from_observation(observation)
        if projection is not None:
            projections.append(projection)
        elif reason:
            reasons.append(reason)
    return summarize_projections(projections, reasons)


def project_from_task_rows(rows: Iterable[Mapping[str, Any]],
                           task_id: str) -> dict[str, Any]:
    """Project parameter roles from the observations one task actually recorded.

    Two sources are legitimate and they are not interchangeable:

    * **probe observations** (`action_observed` carrying a signed receipt) count only when
      a signed `active_probe_summary` of this task bound their action id -- an observation
      nothing vouches for must not steer a report.
    * **manually replayed HTTP observations** (`browser_observation_batch`) are recorded by
      the desktop on the user's explicit confirmation, so they are already bound to the
      task.  Their ledger carries redacted key names (`query_keys`) and no body field names,
      which is why a replayed POST reports "not projected" rather than an empty role set.

    Keeping both in one function is deliberate: the report and the model context must not
    drift into two different definitions of "which parameter was touched".
    """
    bound: set[str] = set()
    for row in rows:
        payload = row.get('payload')
        if (row.get('type') != 'active_probe_summary' or not isinstance(payload, dict) or
                payload.get('task_id') != task_id):
            continue
        for action_id in payload.get('action_ids') or []:
            if isinstance(action_id, str):
                bound.add(action_id)
    projections: list[Mapping[str, Any]] = []
    reasons: list[str] = []
    probe_actions = 0
    replay_observations = 0
    evidence_prefixes: set[str] = set()
    for row in rows:
        kind = row.get('type')
        payload = row.get('payload')
        if not isinstance(payload, dict):
            continue
        if kind == 'action_observed':
            if payload.get('action_id') not in bound:
                continue
            signed = payload.get('signed_receipt')
            body = signed.get('body') if isinstance(signed, dict) else None
            observation = body.get('observation') if isinstance(body, dict) else None
            if not isinstance(observation, dict):
                continue
            projection, reason = project_from_observation(observation)
            if projection is not None:
                projections.append(projection)
                probe_actions += 1
                digest = payload.get('evidence_sha256')
                if isinstance(digest, str) and len(digest) == 64:
                    evidence_prefixes.add(digest[:EVIDENCE_PREFIX_CHARS])
            elif reason:
                reasons.append(reason)
        elif kind == 'browser_observation_batch':
            for item in payload.get('observations') or []:
                if not isinstance(item, dict):
                    continue
                keys = item.get('query_keys')
                observation = {
                    'method': item.get('method'),
                    'query_field_names': list(keys) if isinstance(keys, list) else [],
                }
                projection, reason = project_from_observation(observation)
                if projection is not None:
                    projections.append(projection)
                    replay_observations += 1
                elif reason:
                    reasons.append(reason)
    projection = summarize_projections(projections, reasons)
    sources = probe_actions + replay_observations
    if sources:
        # Traceability, not authority: the reader can tell which signed receipts this
        # localisation rests on, and the prefixes are only a pointer into the report's
        # own receipt lists.  No name, no value, no verdict follows from this.
        projection['locator_evidence'] = {
            'signed_sources': sources,
            'probe_actions': probe_actions,
            'replay_observations': replay_observations,
            'evidence_sha256_prefixes': sorted(evidence_prefixes),
            'prefix_chars': EVIDENCE_PREFIX_CHARS,
            'finding_authority': False,
        }
    return projection


__all__ = [
    "PARAMETER_ROLES", "UNKNOWN_ROLE", "PLACEMENTS", "TAXONOMY_VERSION",
    "CLASSIFICATION_BASIS", "declared_roles_without_fallback", "classify_param_role",
    "project_parameters", "project_from_observation", "summarize_projections",
    "project_observations", "project_from_task_rows",
]
