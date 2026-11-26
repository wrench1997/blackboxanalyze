"""The evidence guard must actually detect a mutation, and must stay installed.

Round 124's non-determinism came from a test that rewrote a recorded artifact in place.  The guard in
`tests/conftest.py` turns that class of bug into a loud failure; these tests keep the guard itself honest,
because a guard nobody verifies is indistinguishable from no guard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.research_artifact_guard import changed, describe, snapshot  # noqa: E402

CONFTEST = ROOT / "tests" / "conftest.py"


def test_an_identical_directory_reports_nothing(tmp_path) -> None:
    (tmp_path / "a.json").write_text('{"k": 1}', encoding="utf-8")
    (tmp_path / "nested").mkdir()
    before = snapshot(tmp_path)
    assert changed(before, snapshot(tmp_path)) == []
    # A subdirectory's inner files must not be tracked: `research/` has tens of thousands of them.
    (tmp_path / "nested" / "b.json").write_text("{}", encoding="utf-8")
    assert changed(before, snapshot(tmp_path)) == []


def test_a_rewritten_artifact_is_reported(tmp_path) -> None:
    target = tmp_path / "recorded.json"
    target.write_text(json.dumps({"n": 1}), encoding="utf-8")
    before = snapshot(tmp_path)
    target.write_text(json.dumps({"n": 2}), encoding="utf-8")
    assert changed(before, snapshot(tmp_path)) == ["recorded.json"]


def test_a_same_size_content_change_is_reported(tmp_path) -> None:
    """Small artifacts are compared by content, so a rewrite that keeps the size still shows up."""
    target = tmp_path / "same.json"
    target.write_text('{"n": 1}', encoding="utf-8")
    before = snapshot(tmp_path)
    target.write_text('{"n": 2}', encoding="utf-8")
    assert changed(before, snapshot(tmp_path)) == ["same.json"]


def test_an_identical_rewrite_is_not_reported_and_that_is_a_known_limit(tmp_path) -> None:
    """Documented limit: if the bytes are unchanged, the guard cannot see the write.

    This started as an assertion that identical rewrites *were* caught; it failed (round 129) because two
    writes can land in the same timestamp tick, and stat then cannot tell them apart. Rather than assert a
    property the implementation does not have, the limit is pinned here: the guard exists to catch changes
    to recorded evidence, and unchanged evidence is not changed evidence.
    """
    target = tmp_path / "same.json"
    target.write_text("{}", encoding="utf-8")
    before = snapshot(tmp_path)
    target.write_text("{}", encoding="utf-8")
    assert changed(before, snapshot(tmp_path)) == []


def test_created_and_deleted_files_are_both_reported(tmp_path) -> None:
    keeper = tmp_path / "keeper.json"
    gone = tmp_path / "gone.json"
    keeper.write_text("{}", encoding="utf-8")
    gone.write_text("{}", encoding="utf-8")
    before = snapshot(tmp_path)
    gone.unlink()
    (tmp_path / "new.json").write_text("{}", encoding="utf-8")
    assert changed(before, snapshot(tmp_path)) == ["gone.json", "new.json"]


def test_the_message_names_the_count_and_stays_short(tmp_path) -> None:
    message = describe([f"f{i}.json" for i in range(12)])
    assert "12 file(s) under research/ changed" in message
    assert "(+4 more)" in message


def test_the_guard_is_installed_autouse_and_session_scoped() -> None:
    """Cheap regression against someone deleting the fixture to make a red suite green."""
    source = CONFTEST.read_text(encoding="utf-8")
    assert '@pytest.fixture(scope="session", autouse=True)' in source
    assert "before = snapshot(RESEARCH)" in source
    assert "assert not moved, describe(moved)" in source
