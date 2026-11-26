from __future__ import annotations

import json

import pytest

from scripts import preflight_desktop_vulnerableapp_browser as preflight


def test_rendered_page_projection_keeps_only_structure_and_hash() -> None:
    html = (
        b'<!doctype html><html><head><title>Lab page</title>'
        b'<script src="/assets/app.js"></script>'
        b'<script src="https://cdn.example.invalid/app.js"></script>'
        b'<script>const secret="never persist this";</script></head>'
        b'<body><form method="post" action="/submit"><input name="token" value="secret-value">'
        b'<button>Send</button></form><a href="/next">Next</a></body></html>'
    )

    result = preflight.project_rendered_page(html)
    serialized = json.dumps(result)

    assert result["rendered_dom_bytes"] == len(html)
    assert len(result["rendered_dom_sha256"]) == 64
    assert result["shape"]["form_count"] == 1
    assert result["shape"]["form_methods"] == ["POST"]
    assert result["shape"]["form_control_count"] == 2
    assert result["shape"]["script_count"] == 3
    assert result["shape"]["same_origin_script_count"] == 1
    assert result["shape"]["external_script_count"] == 1
    assert result["shape"]["inline_script_count"] == 1
    assert "secret-value" not in serialized
    assert "never persist this" not in serialized
    assert "cdn.example.invalid" not in serialized


@pytest.mark.parametrize(
    "host_update,mounts,expected",
    [
        ({"NetworkMode": "bridge"}, [], "target_network_mode"),
        ({"PortBindings": {"9090/tcp": [{"HostPort": "9090"}]}}, [], "target_bind_or_port"),
        ({"Binds": ["C:/Users:/host"]}, [], "target_bind_or_port"),
        ({"ReadonlyRootfs": False}, [], "target_readonly_rootfs"),
        ({}, [{"Type": "bind", "Destination": "/app"}], "target_non_tmpfs_mount"),
    ],
)
def test_target_isolation_gate_rejects_escape_conditions(host_update, mounts, expected) -> None:
    host = {
        "NetworkMode": "none",
        "ReadonlyRootfs": True,
        "Binds": [],
        "PortBindings": {},
        "CapDrop": ["ALL"],
        "SecurityOpt": ["no-new-privileges"],
        "Privileged": False,
    }
    host.update(host_update)
    inspected = {"Image": preflight.TARGET_IMAGE_ID, "HostConfig": host, "Mounts": mounts}

    assert expected in preflight._target_failures(inspected)


def test_browser_must_share_exact_target_namespace_and_unprivileged_contract() -> None:
    inspected = {
        "Image": preflight.BROWSER_IMAGE_ID,
        "Name": "/browser",
        "HostConfig": {
            "NetworkMode": "container:wrong-target",
            "ReadonlyRootfs": True,
            "Binds": [],
            "PortBindings": {},
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"],
            "Privileged": False,
        },
        "Mounts": [],
        "Config": {"User": "1001:1001"},
    }

    assert preflight._browser_failures(inspected, "target-id", "target-name") == [
        "browser_namespace_not_target"
    ]
