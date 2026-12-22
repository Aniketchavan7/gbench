# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Security tests for gbench.web.security."""

import socket

import pytest

from gbench.web.security import (
    PathSecurityError,
    SessionManager,
    SlidingWindowRateLimiter,
    ensure_loopback_bind,
    is_loopback_host_header,
    redact_log_line,
    safe_resolve_under,
    security_headers_for_path,
    validate_artifact_rel_path,
    validate_remote_endpoint,
    validate_run_id,
)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_ensure_loopback_bind_allows_loopback(host):
    assert ensure_loopback_bind(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.0.1", "evil.com", ""])
def test_ensure_loopback_bind_rejects_non_loopback(host):
    with pytest.raises(ValueError):
        ensure_loopback_bind(host)


@pytest.mark.parametrize(
    "header",
    ["127.0.0.1", "127.0.0.1:8765", "localhost:8765", "[::1]:8765", "::1"],
)
def test_host_header_allows_loopback(header):
    assert is_loopback_host_header(header) is True


@pytest.mark.parametrize(
    "header",
    [
        "",
        "evil.com:8765",
        "127.0.0.1.evil.com",
        "127.0.0.1.evil.com:8765",
        "localhost.attacker.org:8765",
        "127.0.0.1:99999",
        "127.0.0.1:abc",
    ],
)
def test_host_header_rejects_dns_rebinding(header):
    assert is_loopback_host_header(header) is False


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[2002:a9fe:a9fe::1]/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://169.254.10.20:8000/v1",
        "http://[fe80::1]:8000/v1",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.goog/v1",
        "file:///etc/passwd",
        "ftp://127.0.0.1/v1",
        "gopher://127.0.0.1:8000/_",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://@127.0.0.1:8000/v1",
        "http://0.0.0.0:8000/v1",
    ],
)
def test_ssrf_blocks_dangerous_endpoints(url):
    with pytest.raises(ValueError):
        validate_remote_endpoint(url)


def test_ssrf_blocks_unresolvable_host_fail_closed(monkeypatch):
    def fail_dns(*args, **kwargs):
        raise socket.gaierror("NXDOMAIN")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)
    with pytest.raises(ValueError, match="resolve"):
        validate_remote_endpoint("http://nonexistent.invalid:8000/v1")


def test_ssrf_blocks_dns_rebinding_to_link_local(monkeypatch):
    def fake_dns(*args, **kwargs):
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("169.254.169.254", 8000),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    with pytest.raises(ValueError, match="link-local|metadata|blocked"):
        validate_remote_endpoint("http://rebind.example:8000/v1")


@pytest.mark.parametrize(
    "addr",
    ["100.100.100.200", "fd00:ec2::254", "::ffff:169.254.169.254"],
)
def test_ssrf_blocks_dns_resolved_metadata_ips(monkeypatch, addr):
    family = socket.AF_INET6 if ":" in addr else socket.AF_INET

    def fake_dns(*args, **kwargs):
        return [(family, socket.SOCK_STREAM, 6, "", (addr, 8000))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    with pytest.raises(ValueError, match="metadata|link-local|blocked"):
        validate_remote_endpoint("http://rebind-meta.example:8000/v1")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1",
        "http://localhost:11434/v1",
        "http://10.0.0.5:8000/v1",
        "https://8.8.8.8:8443/v1",
    ],
)
def test_ssrf_permits_valid_endpoints(url):
    assert validate_remote_endpoint(url) == url


@pytest.mark.parametrize(
    "bad_id",
    [
        "../etc/passwd",
        "%2e%2e",
        "%2e%2e/etc",
        "run..id",
        ".hidden",
        "a/b",
        "a\\b",
        "",
        "bad\x00id",
    ],
)
def test_validate_run_id_rejects_traversal(bad_id):
    with pytest.raises(PathSecurityError):
        validate_run_id(bad_id)


def test_validate_run_id_accepts_valid_names():
    assert validate_run_id("04-12-103000") == "04-12-103000"
    assert validate_run_id("pool-04-12-103000-2") == "pool-04-12-103000-2"


def test_safe_resolve_under_blocks_traversal_and_symlinks(tmp_path):
    base = tmp_path / "runs"
    base.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    ok_file = base / "04-12-100000" / "metadata.json"
    ok_file.parent.mkdir()
    ok_file.write_text("{}", encoding="utf-8")
    assert safe_resolve_under(base, "04-12-100000", "metadata.json") == (
        ok_file.resolve()
    )

    for bad in ("../secret.txt", "%2e%2e/secret.txt", "04-12-100000/../../x"):
        with pytest.raises(PathSecurityError):
            safe_resolve_under(base, bad)

    symlink = base / "04-12-100000" / "escape.txt"
    try:
        symlink.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("symlink creation requires elevated privilege")
        raise
    with pytest.raises(PathSecurityError):
        safe_resolve_under(base, "04-12-100000", "escape.txt")


@pytest.mark.parametrize(
    "bad_path",
    [
        "D:secret.txt",
        "sub/D:secret.txt",
        "sub/C:/Windows/win.ini",
        "04-12-100000/D:secret.txt",
    ],
)
def test_nested_drive_letter_segments_blocked(tmp_path, bad_path):
    with pytest.raises(PathSecurityError):
        validate_artifact_rel_path(bad_path)
    with pytest.raises(PathSecurityError):
        safe_resolve_under(tmp_path, bad_path)


def test_session_manager_csprng_and_csrf():
    mgr = SessionManager()
    assert len(mgr.bootstrap_token) >= 32
    assert mgr.verify_bootstrap(mgr.bootstrap_token) is True
    assert mgr.verify_bootstrap("wrong-token") is False

    sess = mgr.create_session()
    assert sess.session_id != mgr.bootstrap_token
    assert len(sess.csrf_token) >= 32
    assert mgr.verify_session(sess.session_id) is True
    assert mgr.verify_csrf(sess.session_id, sess.csrf_token) is True
    assert mgr.verify_csrf(sess.session_id, "wrong") is False
    mgr.revoke_session(sess.session_id)
    assert mgr.verify_session(sess.session_id) is False


def test_sliding_window_rate_limiter():
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=3, window_seconds=10.0, clock=lambda: now[0]
    )
    assert limiter.allow("127.0.0.1")[0] is True
    assert limiter.allow("127.0.0.1")[0] is True
    assert limiter.allow("127.0.0.1")[0] is True
    allowed, retry = limiter.allow("127.0.0.1")
    assert allowed is False
    assert retry > 0
    now[0] += 11.0
    assert limiter.allow("127.0.0.1")[0] is True


def test_security_headers_policy():
    api_headers = security_headers_for_path("/api/jobs")
    csp = api_headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp
    assert "unsafe-inline" not in csp.split("script-src", 1)[1].split(";")[0]
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert api_headers["X-Content-Type-Options"] == "nosniff"
    assert api_headers["X-Frame-Options"] == "DENY"
    assert api_headers["Cache-Control"] == "no-store"

    spa_headers = security_headers_for_path("/runs")
    assert "Cache-Control" not in spa_headers


def test_redact_log_line_strips_env_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_value_12345")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretKeyValue99999")
    line = (
        "Connecting with token hf_super_secret_value_12345 "
        "and AIzaSySecretKeyValue99999"
    )
    redacted = redact_log_line(line)
    assert "hf_super_secret_value_12345" not in redacted
    assert "AIzaSySecretKeyValue99999" not in redacted
    assert "[REDACTED]" in redacted
