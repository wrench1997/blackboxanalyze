from __future__ import annotations

import base64
from pathlib import Path

import pytest

from scripts.v35_webgoat.http_probe import (
    IMAGE,
    IMAGE_DIGEST,
    build_container_command,
    container_name,
    encode_request,
    parse_response,
)


def test_current_webgoat_probe_is_pinned_loopback_and_network_none():
    route_ref = "a" * 64
    name = container_name(seed=35501, route_ref_sha256=route_ref, role="candidate")
    command = build_container_command(name=name, seed=35501, role="candidate")

    assert name == "bba-v35-webgoat-nn-35501-aaaaaaaaaaaaaaaa-candidate"
    assert command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert "--publish" not in command and "-p" not in command
    assert "--volume" not in command and "-v" not in command
    assert command[-1] == IMAGE
    assert IMAGE_DIGEST == "070c2c307ca0fa581ed93cff8ff0338a423fd285ee82c4894719971a55702198"


def test_webgoat_probe_name_and_role_are_bound():
    with pytest.raises(ValueError):
        build_container_command(
            name="bba-v35-webgoat-nn-35501-aaaaaaaaaaaaaaaa-candidate",
            seed=35502,
            role="reference",
        )
    with pytest.raises(ValueError):
        container_name(seed=35501, route_ref_sha256="../bad-path-0000000", role="candidate")


def test_http_probe_accepts_only_reviewed_login_route_and_bounded_body():
    message = encode_request(
        method="GET",
        path="/WebGoat/login",
        cookie="SESSION=ephemeral",
        content_type="text/plain",
        body=b"",
    ).decode("ascii").splitlines()
    assert message[:2] == ["GET", "/WebGoat/login"]
    assert base64.b64decode(message[2]).decode() == "SESSION=ephemeral"
    assert encode_request(method="GET", path="/WebGoat/registration").startswith(b"GET\n/WebGoat/registration\n")
    assert encode_request(method="POST", path="/WebGoat/register.mvc", body=b"username=x").startswith(b"POST\n/WebGoat/register.mvc\n")
    assert encode_request(method="GET", path="/WebGoat/start.mvc").startswith(b"GET\n/WebGoat/start.mvc\n")
    assert encode_request(method="POST", path="/WebGoat/SqlInjection/attack8", body=b"name=x&auth_tan=y").startswith(b"POST\n/WebGoat/SqlInjection/attack8\n")
    with pytest.raises(ValueError, match="not allowlisted"):
        encode_request(method="GET", path="/SqlInjection/attack8")
    with pytest.raises(ValueError, match="exceeds the bound"):
        encode_request(method="POST", path="/WebGoat/login", body=b"x" * (64 * 1024 + 1))


def test_probe_response_parser_keeps_body_in_memory_and_filters_headers():
    body = b"<form name='login'>synthetic</form>"
    raw = (
        b"STATUS\t200\n"
        + b"HEADER\tcontent-type\t" + base64.b64encode(b"text/html; charset=UTF-8") + b"\n"
        + b"HEADER\tset-cookie\t" + base64.b64encode(b"SESSION=ephemeral; Path=/") + b"\n"
        + b"BODY\t" + base64.b64encode(body) + b"\n"
    )
    result = parse_response(raw)
    assert result["status"] == 200
    assert result["body"] == body
    assert result["body_bytes"] == len(body)
    assert result["headers"]["set-cookie"] == ["SESSION=ephemeral; Path=/"]

    with pytest.raises(RuntimeError, match="output_invalid"):
        parse_response(raw.replace(b"content-type", b"server"))


def test_java_probe_compiles_to_supported_runtime_bytecode(tmp_path: Path):
    from scripts.v35_webgoat.http_probe import compile_probe_class

    result = compile_probe_class(tmp_path)
    assert result.name == "LocalWebGoatProbe.class"
    assert result.stat().st_size > 0
