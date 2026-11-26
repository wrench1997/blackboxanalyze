from __future__ import annotations

from pathlib import Path

import pytest

from tests.desktop_e2e_support import resolve_packaged_executable


def _touch_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test executable")
    return path


def test_established_packaged_executable_remains_supported(tmp_path: Path, monkeypatch):
    repo = tmp_path
    desktop = repo / "desktop"
    executable = _touch_executable(
        desktop / "dist" / "win-unpacked" / "Blackbox Analyze.exe"
    )
    monkeypatch.setenv("BBA_DESKTOP_EXECUTABLE", str(executable))
    monkeypatch.delenv("BBA_DESKTOP_STAGED_PACKAGE", raising=False)

    assert resolve_packaged_executable(repo, desktop) == executable.resolve()


def test_staged_package_requires_opt_in_and_expected_layout(tmp_path: Path, monkeypatch):
    repo = tmp_path
    desktop = repo / "desktop"
    executable = _touch_executable(
        repo
        / "research"
        / "desktop_interactive_workbench_v1"
        / "windows-delivery-20261022-test"
        / "win-unpacked"
        / "Blackbox Analyze.exe"
    )
    monkeypatch.setenv("BBA_DESKTOP_EXECUTABLE", str(executable))
    monkeypatch.delenv("BBA_DESKTOP_STAGED_PACKAGE", raising=False)
    with pytest.raises(AssertionError, match="BBA_DESKTOP_STAGED_PACKAGE=1"):
        resolve_packaged_executable(repo, desktop)

    monkeypatch.setenv("BBA_DESKTOP_STAGED_PACKAGE", "1")
    assert resolve_packaged_executable(repo, desktop) == executable.resolve()


def test_versioned_desktop_delivery_is_accepted_only_at_its_exact_layout(
    tmp_path: Path, monkeypatch
):
    repo = tmp_path
    desktop = repo / "desktop"
    executable = _touch_executable(
        desktop
        / "dist"
        / "windows-delivery-20261022-r1"
        / "win-unpacked"
        / "Blackbox Analyze.exe"
    )
    monkeypatch.setenv("BBA_DESKTOP_EXECUTABLE", str(executable))
    monkeypatch.setenv("BBA_DESKTOP_STAGED_PACKAGE", "1")

    assert resolve_packaged_executable(repo, desktop) == executable.resolve()


def test_staged_package_rejects_wrong_root_or_layout(tmp_path: Path, monkeypatch):
    repo = tmp_path
    desktop = repo / "desktop"
    executable = _touch_executable(repo / "elsewhere" / "win-unpacked" / "Blackbox Analyze.exe")
    monkeypatch.setenv("BBA_DESKTOP_EXECUTABLE", str(executable))
    monkeypatch.setenv("BBA_DESKTOP_STAGED_PACKAGE", "1")

    with pytest.raises(AssertionError, match="must remain under"):
        resolve_packaged_executable(repo, desktop)


def test_stage_opt_in_without_executable_fails_closed(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_EXECUTABLE", raising=False)
    monkeypatch.setenv("BBA_DESKTOP_STAGED_PACKAGE", "1")

    with pytest.raises(AssertionError, match="requires BBA_DESKTOP_EXECUTABLE"):
        resolve_packaged_executable(tmp_path, tmp_path / "desktop")
