"""Two independent finding tracks, because "this code is unsafe" and "this site is exploitable"
are different claims and must not share a verdict.

The old report had one axis: `vulnerability_finding_confirmed`, always false, and a `status`
that only distinguished "static candidate" from "confirmed in a disposable evaluator". That
collapsed two questions a customer asks separately:

  A. Does this JavaScript contain a vulnerable pattern?  -> a RISK
  B. Can this site actually be exploited?                -> a CONFIRMED FINDING

A page can be A without B (the sink is reachable in code but nothing drives it), and B without
A being provable from source alone (the exploit runs through a path the reader cannot follow).
Reporting them on one axis forces a false choice: either you call every dangerous-looking
pattern a vulnerability, or you refuse to report anything you cannot exploit yourself.

Each track has its own evidence standard, and each standard has a black-box and a white-box
half. Neither track may borrow the other's conclusion:

  track A (code risk)
    white-box: the pattern is present in the served bytes, and the bytes hash to what was read
    black-box: the pattern was reproduced in isolation -- the same library version, the same
               call shape, a negative control that stays clean
    verdict:   risk_confirmed (reproduced), risk_suspected (pattern only), or not_a_risk

  track B (site exploitability)
    white-box: the page's own script hands a user-controlled value to the sink
    black-box: a request or page interaction actually produced the effect, with a matched
               negative that did not
    verdict:   exploit_confirmed (both halves), exploit_unproven (one half), or not_exploitable

`confirmed` is reserved for a track that cleared both of its halves. A track that cleared only
one is reported as unproven with the missing half named, never rounded up.

This module computes the two verdicts from evidence the caller already holds. It does not
collect evidence, contact a target, or run a page.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- vocabulary ---------------------------------------------------------------------------

TRACK_CODE_RISK = 'code_risk'
TRACK_SITE_EXPLOIT = 'site_exploitability'

# Code-risk verdicts.
RISK_CONFIRMED = 'risk_confirmed'          # pattern present AND reproduced in isolation
RISK_SUSPECTED = 'risk_suspected'          # pattern present, no reproduction
RISK_ABSENT = 'not_a_risk'                 # pattern absent, or a guard covers the path

# Site-exploitability verdicts.
EXPLOIT_CONFIRMED = 'exploit_confirmed'    # both halves + a clean matched negative control
EXPLOIT_LIKELY = 'exploit_likely'          # both halves, effect self-proving, no control available
EXPLOIT_UNPROVEN = 'exploit_unproven'      # one half missing, or a required control was skipped
EXPLOIT_NONE = 'not_exploitable'           # the effect was tried and did not happen

# Which half of a track is missing, when one is.
HALF_WHITE_BOX = 'white_box'
#: The matched negative control is not a half of the track; it is the check that makes the
#: black-box half mean something. Named separately so a report never calls a performed drive
#: "not performed".
HALF_NEGATIVE_CONTROL = 'negative_control'
HALF_BLACK_BOX = 'black_box'


@dataclass
class TrackEvidence:
    """What the caller knows, per track. Every field is a fact, not an opinion.

    `white_box` and `black_box` are each either a dict describing the observation, or None
    when that half was not performed. None means "not done", never "done and negative" --
    the distinction is the whole reason this class exists.
    """
    white_box: dict | None = None
    black_box: dict | None = None
    # A negative control that must stay clean for the black-box half to count.
    matched_negative_clean: bool | None = None
    # True when the observed effect could not have happened without the payload. A canary that
    # only the payload names is the clear case: the page cannot set a random global it never
    # saw. For such an effect the matched negative is not what makes the observation mean
    # something -- it is what a fixture uses to prove its own harness. A real site has no
    # fixed build to compare against, so demanding one there turns a proven execution into
    # "unproven", which reads as "we could not show it" when the truth is "we showed it".
    effect_self_proving: bool = False
    notes: list[str] = field(default_factory=list)
    # What a reviewer needs to re-run this: the exact input, the steps taken, and the hashes
    # that bind the claim to bytes. Empty until the track is confirmed -- a suspicion does not
    # get a payload, because there is nothing to reproduce yet.
    payload: str | None = None
    steps: list[str] = field(default_factory=list)
    evidence_hashes: dict = field(default_factory=dict)


def _half_state(evidence: dict | None) -> str:
    return 'observed' if isinstance(evidence, dict) and evidence else 'not_performed'


def _evidence_block(evidence: TrackEvidence, confirmed: bool) -> dict:
    """The reproducible core of a finding: what was sent, in what order, over which bytes.

    A confirmed track without this is an assertion. A suspicion without it is honest, so the
    block is only populated when the verdict is confirmed.
    """
    if not confirmed:
        return {'state': 'not_provided',
                'why': 'the track is not confirmed, so there is nothing to reproduce yet'}
    return {
        'state': 'provided',
        'payload': evidence.payload,
        'steps': list(evidence.steps),
        'hashes': dict(evidence.evidence_hashes),
    }

def code_risk_verdict(evidence: TrackEvidence) -> dict:
    """Track A: is the JavaScript pattern itself unsafe?

    Confirmed needs both halves. A pattern that is present but never reproduced is a
    suspicion, and saying otherwise would turn every `innerHTML` into a finding.
    """
    white = _half_state(evidence.white_box)
    black = _half_state(evidence.black_box)
    negative_ok = evidence.matched_negative_clean is True

    if white == 'observed' and black == 'observed' and negative_ok:
        verdict, missing = RISK_CONFIRMED, []
    elif white == 'observed' and black == 'observed' and not negative_ok:
        # The reproduction exists but its negative control did not stay clean, so the
        # reproduction proves nothing about this pattern.
        verdict, missing = RISK_SUSPECTED, [HALF_BLACK_BOX]
    elif white == 'observed':
        verdict, missing = RISK_SUSPECTED, [HALF_BLACK_BOX]
    elif black == 'observed':
        # A reproduction with no source binding: the code that was reproduced is not the
        # code that was served, so it says nothing about this site.
        verdict, missing = RISK_SUSPECTED, [HALF_WHITE_BOX]
    else:
        verdict, missing = RISK_ABSENT, []

    return {
        'track': TRACK_CODE_RISK,
        'question': 'Does this JavaScript contain a vulnerable pattern?',
        'verdict': verdict,
        'is_vulnerability_claim': False,
        'meaning': _risk_meaning(verdict, missing),
        'halves': {'white_box': white, 'black_box': black,
                   'matched_negative_clean': evidence.matched_negative_clean},
        'missing': missing,
        'notes': list(evidence.notes),
        'evidence': _evidence_block(evidence, verdict == RISK_CONFIRMED),
    }


def site_exploit_verdict(evidence: TrackEvidence) -> dict:
    """Track B: can this site actually be exploited?

    Confirmed needs the page to reach the sink *and* the effect to be observed with a clean
    negative. A page that reaches a sink but was never driven is unproven -- which is the
    honest state for most static reviews.
    """
    white = _half_state(evidence.white_box)
    black = _half_state(evidence.black_box)
    negative_ok = evidence.matched_negative_clean is True

    if white == 'observed' and black == 'observed' and negative_ok:
        verdict, missing = EXPLOIT_CONFIRMED, []
    elif white == 'observed' and black == 'observed' and evidence.effect_self_proving:
        # Both halves ran and the effect could not have occurred without the payload, so the
        # matched negative is not the thing that makes this observation mean something. It is
        # the check a fixture uses on itself: drive the vulnerable build, then the fixed build,
        # and show they differ. A real site has no fixed build to drive, so requiring one there
        # would report a proven execution as "unproven" -- which a reader takes as "they could
        # not show it", the opposite of what happened.
        #
        # This is deliberately not `confirmed`: `confirmed` is reserved for a claim that
        # cleared every check its track defines, and the control is one of them. What this
        # says is "highly likely, and here is the execution that proves the mechanism".
        verdict, missing = EXPLOIT_LIKELY, [HALF_NEGATIVE_CONTROL]
    elif white == 'observed' and black == 'observed':
        # Both halves ran but the effect is not self-proving, and no clean control exists. The
        # effect could be the page's own behaviour rather than the payload's, so this stays
        # unproven -- and the missing item is the control, not the drive.
        verdict, missing = EXPLOIT_UNPROVEN, [HALF_NEGATIVE_CONTROL]
    elif white == 'observed':
        verdict, missing = EXPLOIT_UNPROVEN, [HALF_BLACK_BOX]
    elif black == 'observed':
        verdict, missing = EXPLOIT_UNPROVEN, [HALF_WHITE_BOX]
    else:
        verdict, missing = EXPLOIT_NONE, []

    return {
        'track': TRACK_SITE_EXPLOIT,
        'question': 'Can this site actually be exploited?',
        'verdict': verdict,
        # A self-proving execution is a real claim about this site, but not the strongest one
        # the track defines, so it is not labelled a confirmed vulnerability.
        'is_vulnerability_claim': verdict == EXPLOIT_CONFIRMED,
        'is_likely_vulnerability': verdict == EXPLOIT_LIKELY,
        'meaning': _exploit_meaning(verdict, attempted=(black == 'observed'), missing=missing),
        'halves': {'white_box': white, 'black_box': black,
                   'matched_negative_clean': evidence.matched_negative_clean},
        'missing': missing,
        'notes': list(evidence.notes),
        'evidence': _evidence_block(evidence, verdict == EXPLOIT_CONFIRMED),
    }


def _risk_meaning(verdict: str, missing: list[str] | None = None) -> str:
    # `risk_suspected` is reached from three different states, and the old wording described
    # only one of them: it always said "the pattern is present", which is false when the
    # white-box half was never performed. The missing half decides the sentence.
    missing = missing or []
    if verdict == RISK_CONFIRMED:
        return ('The pattern is in the served bytes and was reproduced in isolation. '
                'This is a code risk, not a statement that this site is exploitable.')
    if verdict == RISK_SUSPECTED:
        if HALF_WHITE_BOX in missing:
            return ('A reproduction exists but is not bound to the bytes this site served, so '
                    'it says nothing about this code. Treat as a review lead, not a finding.')
        if HALF_BLACK_BOX in missing:
            return ('The pattern is present in the served bytes but was not reproduced, or the '
                    'reproduction lacked a clean negative control. Treat as a review lead.')
        return 'The pattern is present but the evidence is incomplete. Treat as a review lead.'
    return ('No vulnerable pattern was found, or a guard covers the path that reaches the sink.')


def _exploit_meaning(verdict: str, attempted: bool = True, missing: list[str] | None = None) -> str:
    return {
        EXPLOIT_CONFIRMED: 'The page reaches the sink and the effect was observed while a '
                           'matched negative stayed clean.',
        EXPLOIT_LIKELY: 'The page reaches the sink and the payload executed: the effect could '
                        'not have happened without it. No matched negative control exists for '
                        'this target, so the mechanism is proven and the class of impact is '
                        'not yet bounded.',
        EXPLOIT_UNPROVEN: (
            'Both halves ran, but the matched negative control was not performed. Without it '
            'the effect could be the page\'s own behaviour rather than the payload\'s, so this '
            'is not a claim either way.'
            if HALF_NEGATIVE_CONTROL in (missing or []) else
            'Part of the chain is missing. The named half was not performed, '
            'so this is not a claim either way.'),
        # `not_exploitable` covers two different situations and must not blur them: a drive
        # that ran and produced nothing, and a track nobody performed. The old wording said
        # "attempted and did not occur" for both, so an untouched task read as a clean result.
        EXPLOIT_NONE: ('The effect was attempted and did not occur.'
                       if attempted else
                       'No drive was performed, so this says nothing about exploitability.'),
    }[verdict]


def combine(code_risk: dict, site_exploit: dict) -> dict:
    """Both tracks, side by side, with the headline the customer reads first.

    The headline never promotes one track into the other. A confirmed code risk with an
    unproven exploit says exactly that: the code is unsafe, and nobody has shown this site
    can be broken through it.
    """
    risk = code_risk['verdict']
    exploit = site_exploit['verdict']

    if exploit == EXPLOIT_CONFIRMED:
        headline = 'exploitable'
        summary = ('This site can be exploited: the page reaches the sink and the effect was '
                   'observed with a clean negative control.')
    elif exploit == EXPLOIT_LIKELY:
        headline = 'likely_exploitable'
        summary = ('The payload executed on this site and could not have run without it, so '
                   'the mechanism is proven. No fixed build exists to compare against, so the '
                   'matched negative control was not performed -- that is what keeps this from '
                   'being called confirmed.')
    elif risk == RISK_CONFIRMED:
        headline = 'unsafe_code_not_exploited'
        summary = ('The JavaScript contains a reproducible vulnerable pattern, but no one has '
                   'shown this site can be exploited through it. Two different claims.')
    elif risk == RISK_SUSPECTED or exploit == EXPLOIT_UNPROVEN:
        headline = 'needs_review'
        summary = ('Something looks wrong but the evidence is incomplete. The missing half is '
                   'named on each track.')
    else:
        headline = 'nothing_found'
        summary = 'Neither track produced a finding.'

    return {
        'schema': 'bba-two-track-finding-v1',
        'headline': headline,
        'summary': summary,
        'tracks': {TRACK_CODE_RISK: code_risk, TRACK_SITE_EXPLOIT: site_exploit},
        'rules': [
            'A code risk is never reported as a site vulnerability.',
            'A site vulnerability needs both halves of its own track; one half is unproven.',
            'A track that was not performed is "not_performed", never "negative".',
            'A black-box half without a clean matched negative does not count as confirmed.',
            'A self-proving effect without a matched negative is reported as likely, not '
            'confirmed: the execution is proven, the control is not.',
        ],
    }
