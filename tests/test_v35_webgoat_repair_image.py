from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from scripts.v35_webgoat.repair_image import (
    REPAIR_BUNDLE,
    REPAIR_ID,
    PATCHED_CLASS_JAVAC_FLAGS,
    SOURCE_SHA256,
    UPSTREAM_SOURCE,
    patch_source,
    replace_jar_entry,
    sha256_file,
)


def test_repair_source_is_the_pinned_release_snapshot():
    assert UPSTREAM_SOURCE.is_file()
    assert sha256_file(UPSTREAM_SOURCE) == SOURCE_SHA256
    assert "-parameters" in PATCHED_CLASS_JAVAC_FLAGS


def test_attack8_repair_binds_both_fields_on_the_same_route():
    original = UPSTREAM_SOURCE.read_text(encoding="utf-8")
    repaired = patch_source(original)

    assert '@PostMapping("/SqlInjection/attack8")' in repaired
    assert 'String query = "SELECT * FROM employees WHERE last_name = ? AND auth_tan = ?";' in repaired
    assert "statement.setString(1, name);" in repaired
    assert "statement.setString(2, auth_tan);" in repaired
    assert "connection.prepareStatement(" in repaired
    assert "query, ResultSet.TYPE_SCROLL_INSENSITIVE, ResultSet.CONCUR_READ_ONLY" in repaired
    assert "statement.executeQuery()" in repaired
    assert "statement.setString(1, time);" in repaired
    assert "statement.setString(2, action);" in repaired
    assert "connection.prepareStatement(logQuery)" in repaired
    assert "prepareStatement(logQuery, TYPE_SCROLL_SENSITIVE" not in repaired
    assert "VALUES (?, ?)" in repaired
    assert REPAIR_ID == "webgoat-attack8-prepared-statement-v1"
    assert REPAIR_BUNDLE.name == "webgoat_sql_repair_v1"
    assert "executeQuery(query)" not in repaired
    assert "last_name = '" not in repaired


def test_repair_builder_rejects_source_drift_before_building():
    source = UPSTREAM_SOURCE.read_text(encoding="utf-8")
    changed = source.replace(
        "  protected AttackResult injectableQueryConfidentiality(",
        "  protected AttackResult renamedMethod(",
        1,
    )
    with pytest.raises(ValueError, match="structure changed"):
        patch_source(changed)


def test_repair_patch_rejects_upstream_query_drift():
    source = UPSTREAM_SOURCE.read_text(encoding="utf-8")
    changed = source.replace("+ auth_tan", "+ normalize(auth_tan)", 1)
    with pytest.raises(ValueError, match="query/logger shape changed"):
        patch_source(changed)


def test_jar_entry_replacement_preserves_order_and_all_other_entry_bytes(tmp_path: Path):
    source = tmp_path / "source.jar"
    output = tmp_path / "patched.jar"
    entries = [("META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\n", zipfile.ZIP_STORED),
               ("BOOT-INF/classes/Route.class", b"old-class", zipfile.ZIP_DEFLATED),
               ("BOOT-INF/lib/library.jar", b"nested-library-bytes", zipfile.ZIP_STORED)]
    with zipfile.ZipFile(source, "w") as archive:
        for name, data, compression in entries:
            archive.writestr(name, data, compress_type=compression)

    replace_jar_entry(source, output, "BOOT-INF/classes/Route.class", b"new-class")

    with zipfile.ZipFile(source) as before, zipfile.ZipFile(output) as after:
        assert after.namelist() == before.namelist()
        assert after.getinfo("BOOT-INF/lib/library.jar").compress_type == zipfile.ZIP_STORED
        assert after.getinfo("BOOT-INF/classes/Route.class").compress_type == zipfile.ZIP_DEFLATED
        assert after.read("META-INF/MANIFEST.MF") == before.read("META-INF/MANIFEST.MF")
        assert after.read("BOOT-INF/lib/library.jar") == before.read("BOOT-INF/lib/library.jar")
        assert after.read("BOOT-INF/classes/Route.class") == b"new-class"
