"""Read-only scoped accuracy; oracle truth is never a model input.

Abstained positives remain in recall's denominator. Abstained negatives do not
become true negatives. This module grants no confirmation or send authority.
"""
from collections import Counter
from math import sqrt


def _rate(numerator, denominator):
    if not denominator:
        return {'value': None, 'numerator': numerator, 'denominator': 0,
                'wilson_95': None}
    p = numerator / denominator
    z = 1.959963984540054
    scale = 1 + z*z/denominator
    center = (p + z*z/(2*denominator)) / scale
    radius = z*sqrt(p*(1-p)/denominator + z*z/(4*denominator**2))/scale
    return {'value': p, 'numerator': numerator, 'denominator': denominator,
            'wilson_95': [max(0, center-radius), min(1, center+radius)]}


def detection_accuracy(rows):
    rows = list(rows)
    if not rows:
        raise ValueError('empty_accuracy_cohort')
    seen = set()
    counts = Counter(tp=0, fp=0, tn=0, fn=0, positive_abstained=0,
                     negative_abstained=0)
    for row in rows:
        identity = row['case_id']
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError('duplicate_or_invalid_case_id')
        seen.add(identity)
        truth, decision = row['truth'], row['decision']
        if truth not in ('positive', 'negative'):
            raise ValueError('unknown_truth_not_scoreable')
        if decision not in ('positive', 'negative', 'abstain'):
            raise ValueError('invalid_detection_decision')
        if decision == 'abstain':
            counts[truth+'_abstained'] += 1
        else:
            counts[{('positive','positive'):'tp', ('positive','negative'):'fn',
                    ('negative','positive'):'fp', ('negative','negative'):'tn'}
                   [truth, decision]] += 1
    tp, fp, tn, fn = (counts[k] for k in ('tp','fp','tn','fn'))
    positives = tp + fn + counts['positive_abstained']
    negatives = tn + fp + counts['negative_abstained']
    decided = tp + fp + tn + fn
    return {'schema': 'bba-scoped-detection-accuracy-v1', 'counts': dict(counts),
            'precision': _rate(tp, tp+fp), 'recall': _rate(tp, positives),
            'miss_rate': _rate(fn+counts['positive_abstained'], positives),
            'false_positive_rate': _rate(fp, negatives),
            'specificity_with_abstention': _rate(tn, negatives),
            'coverage': _rate(decided, len(rows)),
            'all_case_accuracy': _rate(tp+tn, len(rows)),
            'conditional_accuracy': _rate(tp+tn, decided),
            'confirmation_authority': False,
            'repair_learning_required': False}
