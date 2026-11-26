"""D2 belief definition: prior and posterior as **counts of independent evidence**, not a hardcoded name.

The measurement that forced this (rounds 30-32) is that `belief_prior_bucket` is constant in 19/19
cohorts, so the axis records which arm a row belongs to, not a belief state.  D2 replaces the constant
with something the row itself can justify:

    prior_bucket     = bucket(number of independent evidence items BEFORE this step)
    posterior_bucket = bucket(number of independent evidence items AFTER this step)

Only the definition lives here.  Applying it to a collector is a separate change, because the honest
question "does B1 (prior varies) now hold across cohorts?" can only be answered by re-measuring after
the producer emits these numbers.

**What counts as an item, and why the list is closed.** An item must be a distinct question about the
observation, not a distinct string about the same question: `failure_class` and `error_shape` are two
spellings of "the request failed", so counting both would inflate the count without adding evidence.
The domain is therefore a small closed set, each member mapped from one field.
"""
from __future__ import annotations

from typing import Any, Mapping

#: Closed domain.  Adding a member is a semantic change: it changes what "one piece of evidence" means
#: and therefore every count derived from it.
EVIDENCE_ITEMS: tuple[str, ...] = (
    "typed_answer",       # a typed oracle returned a typed answer rather than "unknown"
    "negative_control",   # a negative control was run and recorded
    "failure_signature",  # the exchange failed in an observable, classified way
    "observation_delta",  # this observation differs from the previous one on a named axis
    "replay_ready",       # the row is replayable, i.e. the evidence can be re-derived
)

#: Sentinel values that mean "nothing to see", borrowed from the source-row vocabulary so the two
#: cannot drift apart.
_ABSENT = frozenset({"", "absent", "none", "not_observed", "unknown", "not_applicable"})

_BUCKETS: tuple[tuple[int, str], ...] = ((0, "zero"), (1, "one"), (2, "two"), (3, "few"))


def _present(value: Any) -> bool:
    return str(value if value is not None else "not_observed").strip().casefold() not in _ABSENT


def independent_evidence_items(observation: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated evidence items an observation actually carries.

    The mapping is deliberately one field per item so a caller cannot add a second item for the same
    question.
    """
    if not isinstance(observation, Mapping):
        raise TypeError("observation must be a mapping")
    belief = observation.get("belief_and_replay")
    belief = belief if isinstance(belief, Mapping) else {}
    failure = observation.get("failure_feedback")
    failure = failure if isinstance(failure, Mapping) else {}

    found: list[str] = []
    if _present(belief.get("typed_available")):
        found.append("typed_answer")
    if _present(belief.get("negative_control")):
        found.append("negative_control")
    if _present(failure.get("failure_class")):
        found.append("failure_signature")
    if _present(belief.get("observation_delta_axis")):
        found.append("observation_delta")
    if _present(belief.get("replay_ready")):
        found.append("replay_ready")
    return tuple(sorted(set(found)))


def evidence_bucket(count: int) -> str:
    """Bucket an evidence count with the same vocabulary the tokenizer uses for counts."""
    if type(count) is not int or count < 0:
        raise ValueError("evidence count must be a non-negative int")
    for upper, label in _BUCKETS:
        if count <= upper:
            return label
    return "many"


#: The belief fields are declared over a **three-level** domain, not over count words.  Writing
#: `zero/one/two/few/many` into `belief_prior_bucket` makes the tokenizer reject the row
#: (`unsupported_enum_category`), measured in round 61.  So the count is projected onto the declared
#: domain here instead of widening the ontology: that keeps the contract untouched and makes the value
#: derived rather than written by hand.
_BELIEF_RANK: tuple[tuple[int, str], ...] = ((0, "low"), (1, "mid"))


def evidence_enum(count: int) -> str:
    """Project an evidence count onto the declared `low/mid/high` domain."""
    if type(count) is not int or count < 0:
        raise ValueError("evidence count must be a non-negative int")
    for upper, label in _BELIEF_RANK:
        if count <= upper:
            return label
    return "high"


def belief_buckets(observation: Mapping[str, Any]) -> dict[str, Any]:
    """D2 projection: `prior` excludes this step's own observation, `posterior` includes it.

    A row with no observable delta contributes nothing this step, so prior == posterior — that is not
    a defect, it is the statement "this step produced no new evidence" made visible.
    """
    items = independent_evidence_items(observation)
    posterior_count = len(items)
    prior_count = posterior_count - (1 if "observation_delta" in items else 0)
    return {
        "evidence_items": list(items),
        "prior_count": prior_count,
        "posterior_count": posterior_count,
        "prior_bucket": evidence_bucket(prior_count),
        "posterior_bucket": evidence_bucket(posterior_count),
        # Values that may be written into the belief fields: the declared three-level domain.
        "prior_enum": evidence_enum(prior_count),
        "posterior_enum": evidence_enum(posterior_count),
        # B1 in the proposal is "prior varies within a cohort"; a single row cannot show that, so the
        # row only promises prior <= posterior and that both are derived, never declared.
        "prior_is_derived": True,
    }
