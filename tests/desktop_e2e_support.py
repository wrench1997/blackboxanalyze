"""Safe executable selection for isolated Electron E2E tests."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_packaged_executable(repo: Path, desktop: Path) -> Path | None:
    """Resolve the packaged app, allowing a fresh staged build only by opt-in.

    Normal E2E runs keep using Electron from node_modules. Packaged runs may use
    the established desktop/dist build, or (with an explicit stage opt-in) the
    exact win-unpacked layout under a versioned desktop delivery or research
    stage folder. Resolved paths prevent a junction or symlink from escaping.
    """
    requested = os.environ.get("BBA_DESKTOP_EXECUTABLE")
    staged_opt_in = os.environ.get("BBA_DESKTOP_STAGED_PACKAGE") == "1"
    if not requested:
        if staged_opt_in:
            raise AssertionError(
                "BBA_DESKTOP_STAGED_PACKAGE=1 requires BBA_DESKTOP_EXECUTABLE"
            )
        return None

    executable = Path(requested).resolve()
    established = (
        desktop / "dist" / "win-unpacked" / "Blackbox Analyze.exe"
    ).resolve()
    if executable == established and executable.is_file():
        return executable

    if not staged_opt_in:
        raise AssertionError(
            "set BBA_DESKTOP_STAGED_PACKAGE=1 only for an isolated staged build"
        )

    stage_parents = (
        (repo / "research" / "desktop_interactive_workbench_v1").resolve(),
        (desktop / "dist").resolve(),
    )
    configured_stage_root = os.environ.get("BBA_DESKTOP_STAGE_ROOT")
    if configured_stage_root:
        stage_parents += (Path(configured_stage_root).resolve(),)
    relative = None
    for stage_parent in stage_parents:
        try:
            relative = executable.relative_to(stage_parent)
            break
        except ValueError:
            continue
    if relative is None:
        raise AssertionError(
            "staged executable must remain under the desktop delivery or research folder"
        )

    valid_unpackaged_layout = (
        len(relative.parts) == 3
        and relative.parts[0].startswith("windows-delivery-")
        and relative.parts[1] == "win-unpacked"
        and relative.parts[2] == "Blackbox Analyze.exe"
    )
    research_stage_parent = (repo / "research" / "desktop_interactive_workbench_v1").resolve()
    valid_installed_stage_layout = (
        stage_parent == research_stage_parent
        and len(relative.parts) == 2
        and relative.parts[0].startswith("windows-delivery-")
        and "-installed-" in relative.parts[0]
        and relative.parts[1] == "Blackbox Analyze.exe"
    )
    if not (valid_unpackaged_layout or valid_installed_stage_layout) or not executable.is_file():
        raise AssertionError(
            "staged executable must be a versioned win-unpacked build or an explicit "
            "versioned installed stage under research/desktop_interactive_workbench_v1"
        )
    return executable
