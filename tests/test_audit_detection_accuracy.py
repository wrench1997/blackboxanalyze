import pytest
from app.audit_detection_accuracy import detection_accuracy


def test_positive_abstention_is_not_hidden():
    r = detection_accuracy([
        {'case_id':'a','truth':'positive','decision':'positive'},
        {'case_id':'b','truth':'positive','decision':'abstain'},
        {'case_id':'c','truth':'negative','decision':'abstain'},
        {'case_id':'d','truth':'negative','decision':'negative'}])
    assert r['precision']['value'] == 1
    assert r['recall']['value'] == .5
    assert r['miss_rate']['value'] == .5
    assert r['coverage']['value'] == .5
    assert r['all_case_accuracy']['value'] == .5
    assert r['specificity_with_abstention']['value'] == .5
    assert r['counts']['tn'] == 1
    assert r['recall']['wilson_95'][0] < .5 < r['recall']['wilson_95'][1]


def test_all_abstain_has_no_precision_not_perfect_score():
    r = detection_accuracy([{'case_id':'a','truth':'positive','decision':'abstain'}])
    assert r['precision']['value'] is None
    assert r['conditional_accuracy']['value'] is None
    assert r['recall']['value'] == 0
    assert r['coverage']['value'] == 0


@pytest.mark.parametrize('rows', [[],
    [{'case_id':'a','truth':'unknown','decision':'positive'}],
    [{'case_id':'a','truth':'positive','decision':'ASK'}],
    [{'case_id':'a','truth':'positive','decision':'positive'}]*2])
def test_invalid_cohort_rejected(rows):
    with pytest.raises(ValueError): detection_accuracy(rows)


def test_false_positive_and_missed_negative_decision_counted():
    r = detection_accuracy([
        {'case_id':'a','truth':'negative','decision':'positive'},
        {'case_id':'b','truth':'positive','decision':'negative'}])
    assert r['false_positive_rate']['value'] == 1
    assert r['miss_rate']['value'] == 1
    assert r['all_case_accuracy']['value'] == 0
