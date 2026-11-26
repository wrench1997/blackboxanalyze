"""The memory-compaction helper must be safe: archive first, verify, then truncate -- or do nothing.

`AGENTS.md` is load-bearing context, and the harness only reads its first ~64 KB.  The compaction was
done by hand once and the archive hash was mistyped into the file; these tests pin the properties that
made that possible to catch:

* a dry run writes nothing;
* the archive is a byte-identical copy (hash equal) before the source is touched;
* the rewrite keeps everything above the append-only heading and drops only the archived tail;
* an existing archive is never overwritten, and a source already inside budget with an empty tail is
  left alone.
"""
from __future__ import annotations

import hashlib

from scripts.compact_agents_md import main

HEADING = "## 2026-11-02 起的新增记录（append-only）\n\n<!-- 从这里往下追加。 -->\n"

BODY = """# Memory

## 工作与安全边界

- keep this

""" + HEADING + """
## 2026-11-02 r1 — a record that must be archived

- detail
"""


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, text=BODY):
    path.write_text(text, encoding="utf-8")
    return path


def test_dry_run_writes_nothing(tmp_path, capsys) -> None:
    source = _write(tmp_path / "AGENTS.md")
    before = _sha(source)
    assert main(["--file", str(source), "--archive-dir", str(tmp_path), "--dry-run"]) == 0
    assert _sha(source) == before
    assert not list(tmp_path.glob("agents_history_*_full.md"))


def test_compaction_archives_byte_identical_then_truncates(tmp_path) -> None:
    source = _write(tmp_path / "AGENTS.md")
    original = source.read_bytes()
    assert main(["--file", str(source), "--archive-dir", str(tmp_path), "--date", "20261102"]) == 0

    archive = tmp_path / "agents_history_20261102_full.md"
    assert archive.read_bytes() == original
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == hashlib.sha256(original).hexdigest()

    kept = source.read_text(encoding="utf-8")
    assert "## 工作与安全边界" in kept
    assert "起的新增记录" in kept          # the heading survives, so the next round can append
    assert "a record that must be archived" not in kept
    assert len(kept.encode()) < len(original)


def test_an_existing_archive_is_never_overwritten(tmp_path) -> None:
    source = _write(tmp_path / "AGENTS.md")
    archive = tmp_path / "agents_history_20261102_full.md"
    archive.write_text("pre-existing", encoding="utf-8")
    assert main(["--file", str(source), "--archive-dir", str(tmp_path), "--date", "20261102"]) == 2
    assert archive.read_text(encoding="utf-8") == "pre-existing"
    # And the source is untouched when the archive step refuses.
    assert source.read_text(encoding="utf-8") == BODY


def test_an_empty_tail_is_left_alone(tmp_path) -> None:
    text = "# Memory\n\n## 工作与安全边界\n\n- keep\n\n" + HEADING
    source = _write(tmp_path / "AGENTS.md", text)
    before = _sha(source)
    assert main(["--file", str(source), "--archive-dir", str(tmp_path), "--date", "20261102"]) == 0
    assert _sha(source) == before
    assert not list(tmp_path.glob("agents_history_*_full.md"))


def test_a_file_without_the_heading_is_refused(tmp_path) -> None:
    source = _write(tmp_path / "AGENTS.md", "# Memory\n\nno marker here\n")
    try:
        main(["--file", str(source), "--archive-dir", str(tmp_path)])
    except SystemExit as error:
        assert "append_only_heading_not_found" in str(error)
    else:
        raise AssertionError("a file without the append-only heading must be refused")
