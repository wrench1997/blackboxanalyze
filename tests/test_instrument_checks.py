"""The guards exist because both mistakes really happened; these tests pin the exact failure shapes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.instrument_checks import (  # noqa: E402
    InstrumentError,
    assert_disjoint,
    disjointness,
    require_collection,
    split_counts,
)


def test_a_zero_collection_is_refused_rather_than_summarised() -> None:
    """Round 106: zero tests collected, yet 'the command finished' was read as a result."""
    with pytest.raises(InstrumentError) as excinfo:
        require_collection(0, what="pytest tests/test_pg331_*.py")
    assert "nothing was measured" in str(excinfo.value)


def test_a_positive_collection_is_passed_through() -> None:
    assert require_collection(73, what="files") == 73


def test_non_integers_are_refused() -> None:
    for bad in (True, 1.0, "73", None):
        with pytest.raises(InstrumentError):
            require_collection(bad)  # type: ignore[arg-type]


def test_the_truthiness_trick_from_round_108_gave_the_wrong_answer() -> None:
    """`sorted(x) and 'A' or 0` printed the opposite of the truth; the helper does not.

    The overlap here is the *good* case (every unproduced field is optional), and the old expression
    still printed the alarm word, because it tested a non-empty set rather than the set it claimed.
    """
    unproduced = {"a.x", "b.y"}
    optional = {"a.x", "b.y", "c.z"}

    misleading = sorted(unproduced & set(optional)) and "IMPOSSIBLE" or 0
    assert misleading == "IMPOSSIBLE"  # the old, wrong reading

    report = disjointness(unproduced, optional - set(unproduced), left_name="unproduced",
                          right_name="required")
    assert report["disjoint"] is True
    assert report["intersection"] == []


def test_disjointness_reports_the_members_not_only_a_boolean() -> None:
    report = disjointness({"a", "b", "c"}, {"c", "d"})
    assert report["disjoint"] is False
    assert report["intersection"] == ["c"]
    assert report["intersection_size"] == 1

    with pytest.raises(InstrumentError) as excinfo:
        assert_disjoint(report)
    assert "'c'" in str(excinfo.value)


def test_split_counts_computes_required_instead_of_assuming_it() -> None:
    counts = split_counts([f"f{i}" for i in range(5)], {"f4", "f9"})
    assert counts["total"] == 5
    assert counts["optional"] == 2
    assert counts["required"] == 4           # f0..f3; f9 is not in the ontology at all
    assert counts["optional_not_in_total"] == 1
