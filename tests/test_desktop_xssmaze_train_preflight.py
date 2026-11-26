from __future__ import annotations

from scripts import preflight_desktop_xssmaze_train as preflight


def _target_inspection() -> dict:
    return {
        "Image": preflight.TARGET_IMAGE_ID,
        "Config": {"User": "2:2"},
        "HostConfig": {
            "NetworkMode": "none",
            "PortBindings": None,
            "ReadonlyRootfs": True,
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"],
        },
        "Mounts": [{"Type": "tmpfs", "Destination": "/tmp"}],
    }


def test_target_accepts_only_network_none_without_host_mounts_or_ports():
    assert preflight._target_failures(_target_inspection()) == []

    unsafe = _target_inspection()
    unsafe["Mounts"].append({"Type": "bind", "Destination": "/data"})
    unsafe["HostConfig"]["PortBindings"] = {"3000/tcp": [{"HostPort": "3000"}]}
    assert set(preflight._target_failures(unsafe)) == {"non_tmpfs_mount", "published_ports"}


def test_image_pin_matches_repo_digest_not_tagged_display_reference():
    metadata = {
        "Id": preflight.TARGET_IMAGE_ID,
        "RepoDigests": [preflight.TARGET_REPO_DIGEST],
    }
    assert preflight._image_matches_pin(
        metadata,
        image_id=preflight.TARGET_IMAGE_ID,
        repo_digest=preflight.TARGET_REPO_DIGEST,
    )
    assert not preflight._image_matches_pin(
        metadata,
        image_id=preflight.TARGET_IMAGE_ID,
        repo_digest=preflight.TARGET_IMAGE,
    )


def test_bridge_must_share_the_target_network_namespace_without_mounts_or_ports():
    target_id = "a" * 64
    bridge = {
        "Image": preflight.NODE_IMAGE_ID,
        "Config": {"User": "node"},
        "HostConfig": {
            "NetworkMode": f"container:{target_id}",
            "PortBindings": None,
            "ReadonlyRootfs": True,
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"],
        },
        "Mounts": [],
    }
    assert preflight._bridge_failures(bridge, target_id, "target") == []

    bridge["HostConfig"]["NetworkMode"] = "bridge"
    assert "shared_network_namespace" in preflight._bridge_failures(bridge, target_id, "target")
    bridge["HostConfig"]["NetworkMode"] = f"container:{target_id}"
    bridge["Config"]["User"] = "0:0"
    assert "non_root_user" in preflight._bridge_failures(bridge, target_id, "target")


def test_preflight_is_inert_without_explicit_local_train_opt_in(monkeypatch):
    monkeypatch.delenv("BBA_DESKTOP_XSSMAZE_TRAIN_PREFLIGHT", raising=False)

    def forbidden_docker_call(*_args, **_kwargs):
        raise AssertionError("opt-in gate must run before Docker access")

    monkeypatch.setattr(preflight, "_docker", forbidden_docker_call)
    report = preflight.run_preflight()
    assert report["status"] == "blocked_explicit_opt_in_required"
    assert report["training_allowed"] is False
    assert report["model_forwards"] == 0
    assert report["optimizer_steps"] == 0
