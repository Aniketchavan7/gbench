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

"""Security controls for gbench-web: loopback bind, Host, CSRF, SSRF, paths."""

from __future__ import annotations

import ipaddress
import os
import re
import secrets
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

from gbench.utils.redaction import redact_text

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "169.254.169.254",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)
_BLOCKED_METADATA_IPS = frozenset(
    ipaddress.ip_address(h)
    for h in ("169.254.169.254", "100.100.100.200", "fd00:ec2::254")
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HOST_PORT_RE = re.compile(r"^\d{1,5}$")
_RFC_HOSTNAME_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)
_FORBIDDEN_HOST_CHARS = frozenset({"?", "/", "@", "\\"})
MIN_HOSTED_AUTH_TOKEN_LEN = 32
MIN_SESSION_BOOTSTRAP_TOKEN_LEN = 16
CSRF_HEADER_NAME = "X-GBench-CSRF"
SESSION_TTL_SECONDS = 12 * 3600
MAX_ACTIVE_SESSIONS = 64

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


class PathSecurityError(ValueError):
    """Raised when a run ID or path fails containment validation."""


def session_cookie_name(tls_enabled: bool = False) -> str:
    """Return cookie name hardened with __Host- when TLS is active.

    TODO(security): Local development binds plain HTTP on 127.0.0.1, where
    browsers and HTTP clients refuse to return Secure/__Host- cookies over
    unencrypted loopback. When TLS termination is enabled (tls_enabled=True),
    the __Host- prefix and Secure flag are both enforced.
    """
    return "__Host-gbench_session" if tls_enabled else "gbench_session"


def ensure_loopback_bind(host: str) -> str:
    """Verify the server bind address is strictly loopback."""
    clean = (host or "").strip()
    if clean in LOOPBACK_HOSTS:
        return clean
    try:
        ip = ipaddress.ip_address(clean.strip("[]"))
        if ip.is_loopback:
            return clean
    except ValueError:
        pass
    raise ValueError(
        f"Refusing non-loopback bind host {host!r}: "
        "gbench-web must bind strictly to 127.0.0.1 / localhost / ::1"
    )


def _parse_host_port(port_str: str) -> int:
    """Strictly validate an optional Host header port string."""
    if not _HOST_PORT_RE.fullmatch(port_str):
        raise ValueError("invalid port")
    port = int(port_str)
    if not (1 <= port <= 65535):
        raise ValueError("port out of range")
    return port


def _split_host_header(raw: str) -> Tuple[str, Optional[int]]:
    """Parse HTTP Host header strictly into (normalized_host, port_or_none)."""
    if not isinstance(raw, str) or not raw:
        raise ValueError("empty Host header")
    if any(
        c.isspace()
        or ord(c) < 32
        or ord(c) == 127
        or c in _FORBIDDEN_HOST_CHARS
        for c in raw
    ):
        raise ValueError("invalid characters in Host header")

    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            raise ValueError("unclosed IPv6 Host header")
        ip_str = raw[1:end]
        if not ip_str or "%" in ip_str:
            raise ValueError("invalid IPv6 Host header")
        ip_obj = ipaddress.IPv6Address(ip_str)
        rest = raw[end + 1 :]
        if not rest:
            return str(ip_obj), None
        if not rest.startswith(":"):
            raise ValueError("invalid port separator")
        return str(ip_obj), _parse_host_port(rest[1:])

    if "]" in raw:
        raise ValueError("unexpected ']' in Host header")
    colon_count = raw.count(":")
    if colon_count > 1:
        raise ValueError("multiple colons in non-bracketed Host header")
    if colon_count == 1:
        host, port_str = raw.split(":", 1)
        port: Optional[int] = _parse_host_port(port_str)
    else:
        host = raw
        port = None

    host_low = host.lower()
    if not host_low or len(host_low) > 253:
        raise ValueError("invalid Host header length")
    if not _RFC_HOSTNAME_RE.fullmatch(host_low):
        raise ValueError("invalid Host header hostname")
    return host_low, port


def is_loopback_host_header(host_header: Optional[str]) -> bool:
    """Reject DNS-rebinding Host headers not targeting loopback."""
    if not isinstance(host_header, str) or not host_header:
        return False
    if any(
        c.isspace()
        or ord(c) < 32
        or ord(c) == 127
        or c in _FORBIDDEN_HOST_CHARS
        for c in host_header
    ):
        return False
    if not host_header.startswith("[") and host_header.count(":") >= 2:
        if "%" in host_header:
            return False
        try:
            return ipaddress.IPv6Address(host_header).is_loopback
        except ValueError:
            return False
    try:
        host, _port = _split_host_header(host_header)
    except ValueError:
        return False
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_hosted_auth_token(token: str) -> str:
    """Validate an externally configured hosted auth token (fail-closed)."""
    if not isinstance(token, str):
        raise ValueError("GBENCH_WEB_AUTH_TOKEN must be a string")
    if not token:
        raise ValueError("GBENCH_WEB_AUTH_TOKEN must not be empty")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in token):
        raise ValueError(
            "GBENCH_WEB_AUTH_TOKEN must not contain whitespace or control "
            "characters"
        )
    if len(token) < MIN_HOSTED_AUTH_TOKEN_LEN:
        raise ValueError(
            "GBENCH_WEB_AUTH_TOKEN must be at least "
            f"{MIN_HOSTED_AUTH_TOKEN_LEN} characters long"
        )
    return token


def _validate_allowed_host_entry(raw_entry: str) -> str:
    """Validate and normalize one allowed-host entry (no ports or paths)."""
    if not isinstance(raw_entry, str):
        raise ValueError("Allowed host entry must be a string")
    item = raw_entry.strip().lower()
    if not item:
        raise ValueError("Allowed host entry must not be empty")
    if any(
        c.isspace()
        or ord(c) < 32
        or ord(c) == 127
        or c in _FORBIDDEN_HOST_CHARS
        for c in item
    ):
        raise ValueError(f"Invalid characters in allowed host {raw_entry!r}")

    if "*" in item:
        if not item.startswith("*."):
            raise ValueError(
                f"Invalid wildcard in allowed host {raw_entry!r}: "
                "only leading '*.' is supported"
            )
        suffix = item[2:]
        if (
            not suffix
            or "*" in suffix
            or ":" in suffix
            or "[" in suffix
            or "]" in suffix
        ):
            raise ValueError(
                f"Invalid wildcard suffix in allowed host {raw_entry!r}"
            )
        if len(suffix) > 253 or not _RFC_HOSTNAME_RE.fullmatch(suffix):
            raise ValueError(
                f"Invalid wildcard hostname in allowed host {raw_entry!r}"
            )
        if len(suffix.split(".")) < 2:
            raise ValueError(
                f"Wildcard allowed host {raw_entry!r} is too broad: "
                "require at least two domain labels"
            )
        return f"*.{suffix}"

    if "[" in item or "]" in item:
        if not (item.startswith("[") and item.endswith("]")):
            raise ValueError(f"Invalid bracketed host {raw_entry!r}")
        inner = item[1:-1]
        if not inner or "%" in inner:
            raise ValueError(f"Invalid IPv6 allowed host {raw_entry!r}")
        try:
            return str(ipaddress.IPv6Address(inner))
        except ValueError as exc:
            raise ValueError(
                f"Invalid IPv6 allowed host {raw_entry!r}"
            ) from exc

    if ":" in item:
        if item.count(":") == 1 or "%" in item:
            raise ValueError(
                f"Ports are not permitted in allowed host {raw_entry!r}"
            )
        try:
            return str(ipaddress.IPv6Address(item))
        except ValueError as exc:
            raise ValueError(
                f"Invalid allowed host {raw_entry!r}"
            ) from exc

    try:
        return str(ipaddress.ip_address(item))
    except ValueError:
        pass

    if len(item) > 253 or not _RFC_HOSTNAME_RE.fullmatch(item):
        raise ValueError(f"Invalid allowed host {raw_entry!r}")
    return item


def validate_allowed_hosts(hosts: Sequence[str]) -> Tuple[str, ...]:
    """Validate and deduplicate a sequence of allowed-host patterns."""
    if isinstance(hosts, (str, bytes)):
        raise ValueError(
            "allowed_hosts must be a sequence of host strings, "
            "not a bare string"
        )
    normalized = [_validate_allowed_host_entry(entry) for entry in hosts]
    return tuple(dict.fromkeys(normalized))


def parse_allowed_hosts_csv(raw: Optional[str]) -> Tuple[str, ...]:
    """Parse and validate a comma-separated allowed-hosts string."""
    if raw is None:
        return ()
    if not isinstance(raw, str):
        raise ValueError("GBENCH_WEB_ALLOWED_HOSTS must be a string")
    items = [part for part in raw.split(",") if part.strip()]
    return validate_allowed_hosts(items)


def _validate_allowed_origin_entry(raw_entry: str) -> str:
    """Validate and normalize one HTTP(S) origin URL (no '*' or paths)."""
    if not isinstance(raw_entry, str):
        raise ValueError("Allowed origin must be a string")
    stripped = raw_entry.strip()
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in stripped):
        raise ValueError(
            f"Invalid whitespace or control characters in origin {raw_entry!r}"
        )
    item = stripped.rstrip("/")
    if not item or item == "*":
        raise ValueError(f"Invalid allowed origin {raw_entry!r}")
    parsed = urlsplit(item)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Allowed origin {raw_entry!r} must use http or https"
        )
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise ValueError(
            f"Allowed origin {raw_entry!r} must not contain credentials"
        )
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(
            f"Allowed origin {raw_entry!r} must not contain path, query, "
            "or fragment"
        )
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError(
            f"Allowed origin {raw_entry!r} must include a hostname"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            f"Allowed origin {raw_entry!r} has an invalid port"
        ) from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Allowed origin {raw_entry!r} port out of range")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        if len(hostname) > 253 or not _RFC_HOSTNAME_RE.fullmatch(hostname):
            raise ValueError(
                f"Allowed origin {raw_entry!r} has an invalid hostname"
            )
    return f"{scheme}://{parsed.netloc.lower()}"


def validate_allowed_origins(origins: Sequence[str]) -> Tuple[str, ...]:
    """Validate and deduplicate a sequence of HTTP(S) origin strings."""
    if isinstance(origins, (str, bytes)):
        raise ValueError(
            "allowed_origins must be a sequence of origin strings, "
            "not a bare string"
        )
    normalized = [_validate_allowed_origin_entry(entry) for entry in origins]
    return tuple(dict.fromkeys(normalized))


def parse_allowed_origins_csv(raw: Optional[str]) -> Tuple[str, ...]:
    """Parse and validate a comma-separated allowed-origins string."""
    if raw is None:
        return ()
    if not isinstance(raw, str):
        raise ValueError("GBENCH_WEB_ALLOWED_ORIGINS must be a string")
    items = [part for part in raw.split(",") if part.strip()]
    return validate_allowed_origins(items)


def is_allowed_host_header(
    host_header: Optional[str],
    allowed_hosts: Optional[Sequence[str]] = None,
) -> bool:
    """Allow loopback hosts plus explicitly configured external hosts."""
    if is_loopback_host_header(host_header):
        return True
    if not host_header or not allowed_hosts:
        return False
    try:
        host, _port = _split_host_header(host_header)
    except ValueError:
        return False
    for pattern in allowed_hosts:
        pat = (pattern or "").strip().lower().rstrip(".")
        if not pat:
            continue
        if pat.startswith("*.") and len(pat) > 2:
            suffix = pat[1:]
            if host.endswith(suffix) and len(host) > len(suffix):
                return True
        elif host == pat:
            return True
    return False


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> Optional[str]:
    """Return block reason if IP or unwrapped transition addr is unsafe."""
    candidates: list[ipaddress._BaseAddress] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)
    for cand in candidates:
        if cand in _BLOCKED_METADATA_IPS:
            return f"metadata address {cand} is blocked (metadata SSRF guard)"
        if cand.is_link_local:
            return (
                f"link-local address {cand} is blocked (metadata SSRF guard)"
            )
        if cand.is_multicast:
            return f"multicast address {cand} is blocked"
        if cand.is_unspecified:
            return f"unspecified address {cand} is blocked"
    return None


def validate_remote_endpoint(
    url: str, *, resolve_dns: bool = True
) -> str:
    """Validate --remote-endpoint against SSRF and credential smuggling.

    Blocks non-http(s) schemes, embedded userinfo (@), metadata hostnames,
    link-local IPs (169.254.0.0/16, fe80::/10), unspecified/multicast IPs,
    and unresolvable hosts (fail-closed).
    """
    raw = (url or "").strip()
    if not raw or len(raw) > 2048 or any(ord(c) < 32 for c in raw):
        raise ValueError("remote_endpoint must be a valid HTTP(S) URL")
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(
            f"remote_endpoint scheme {parsed.scheme!r} is not allowed; "
            "only http and https are permitted"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "remote_endpoint must not contain embedded credentials (@)"
        )
    if "@" in parsed.netloc:
        raise ValueError(
            "remote_endpoint must not contain '@' userinfo in authority"
        )
    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise ValueError("remote_endpoint must include a hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"remote_endpoint has invalid port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("remote_endpoint port must be in 1..65535")
    if hostname in _BLOCKED_METADATA_HOSTS or hostname.endswith(
        ".metadata.google.internal"
    ):
        raise ValueError(
            f"remote_endpoint host {hostname!r} is blocked (cloud metadata)"
        )
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None:
        reason = _is_blocked_ip(ip)
        if reason:
            raise ValueError(f"remote_endpoint blocked: {reason}")
        return raw

    if resolve_dns:
        target_port = port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(
                hostname, target_port, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise ValueError(
                f"remote_endpoint host {hostname!r} failed to resolve: {exc}"
            ) from exc
        if not infos:
            raise ValueError(
                f"remote_endpoint host {hostname!r} returned no addresses"
            )
        for info in infos:
            addr_raw = info[4][0].split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_raw)
            except ValueError as exc:
                raise ValueError(
                    f"remote_endpoint resolved to invalid IP {addr_raw!r}"
                ) from exc
            reason = _is_blocked_ip(resolved_ip)
            if reason:
                raise ValueError(f"remote_endpoint blocked: {reason}")
    return raw


def validate_run_id(run_id: str) -> str:
    """Validate a run_id against RUN_ID_RE and URL-encoded traversal."""
    if not isinstance(run_id, str):
        raise PathSecurityError("run_id must be a string")
    decoded = unquote(run_id)
    if (
        not decoded
        or decoded != run_id
        and ("/" in decoded or "\\" in decoded or ".." in decoded)
    ):
        raise PathSecurityError(f"unsafe run_id {run_id!r}")
    if any(ch in decoded for ch in ("\x00", "..", "/", "\\")):
        raise PathSecurityError(f"unsafe run_id {run_id!r}")
    if not RUN_ID_RE.fullmatch(decoded):
        raise PathSecurityError(
            f"invalid run_id {run_id!r}: must match {RUN_ID_RE.pattern}"
        )
    return decoded


def validate_artifact_rel_path(rel_path: str) -> str:
    """Validate an artifact relative path against traversal and hidden dirs."""
    if not isinstance(rel_path, str):
        raise PathSecurityError("artifact path must be a string")
    if any(ord(c) < 32 or ord(c) == 127 for c in rel_path):
        raise PathSecurityError("artifact path contains control characters")
    if rel_path.startswith(("/", "\\")) or "\\" in rel_path:
        raise PathSecurityError(f"unsafe artifact path {rel_path!r}")
    decoded = unquote(rel_path)
    if not decoded or any(ord(c) < 32 or ord(c) == 127 for c in decoded):
        raise PathSecurityError("empty or control-char artifact path")
    if decoded.startswith(("/", "\\")) or "\\" in decoded:
        raise PathSecurityError(f"unsafe artifact path {rel_path!r}")
    segs = decoded.split("/")
    if any(len(s) >= 2 and s[1] == ":" for s in segs):
        raise PathSecurityError(
            f"drive path segment not allowed: {rel_path!r}"
        )
    if not segs or any(
        not s or s in (".", "..") or s.startswith(".") for s in segs
    ):
        raise PathSecurityError(
            f"invalid or hidden segment in artifact path {rel_path!r}"
        )
    return "/".join(segs)


def safe_resolve_under(base_dir: Path, *parts: str) -> Path:
    """Resolve `parts` strictly beneath `base_dir`, blocking traversal."""
    base_resolved = base_dir.resolve()
    clean_parts = []
    for part in parts:
        if not isinstance(part, str):
            raise PathSecurityError("path segment must be a string")
        decoded = unquote(part)
        if not decoded or "\x00" in decoded:
            raise PathSecurityError("empty or NUL path segment")
        if decoded.startswith(("/", "\\")) or "\\" in decoded:
            raise PathSecurityError(f"unsafe path segment {part!r}")
        segs = [s for s in decoded.split("/") if s != ""]
        if any(len(s) >= 2 and s[1] == ":" for s in segs):
            raise PathSecurityError(
                f"drive path segment not allowed: {part!r}"
            )
        if not segs or any(s in (".", "..") for s in segs):
            raise PathSecurityError(f"path traversal blocked in {part!r}")
        clean_parts.extend(segs)

    if not clean_parts:
        raise PathSecurityError("no relative path provided")

    current = base_resolved
    for seg in clean_parts:
        current = current / seg
        if current.is_symlink():
            resolved_link = current.resolve()
            if not resolved_link.is_relative_to(base_resolved):
                raise PathSecurityError(
                    f"symlink escape blocked: {current}"
                )
    final = current.resolve()
    if not final.is_relative_to(base_resolved) or final == base_resolved:
        raise PathSecurityError(
            f"resolved path {final} escapes {base_resolved}"
        )
    return final


@dataclass
class SessionRecord:
    """In-memory authenticated browser session."""

    session_id: str
    csrf_token: str
    expires_at: float


class SessionManager:
    """CSPRNG bootstrap token and per-session cookie/CSRF store.

    TODO(security): Local single-user workstation UI authenticates via a
    per-launch CSPRNG bootstrap token exchanged for an HttpOnly session cookie
    and X-GBench-CSRF double-submit token. Multi-user or remote deployments
    should add OAuth 2.0 / OIDC and MFA before exposing beyond loopback.
    """

    def __init__(
        self,
        bootstrap_token: Optional[str] = None,
        ttl_seconds: int = SESSION_TTL_SECONDS,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if bootstrap_token is not None:
            if not isinstance(bootstrap_token, str):
                raise ValueError("bootstrap_token must be a string")
            if not bootstrap_token:
                raise ValueError("bootstrap_token must not be empty")
            if any(
                c.isspace() or ord(c) < 32 or ord(c) == 127
                for c in bootstrap_token
            ):
                raise ValueError(
                    "bootstrap_token must not contain whitespace or control "
                    "characters"
                )
            if len(bootstrap_token) < MIN_SESSION_BOOTSTRAP_TOKEN_LEN:
                raise ValueError(
                    "bootstrap_token must be at least "
                    f"{MIN_SESSION_BOOTSTRAP_TOKEN_LEN} characters long"
                )
            self.bootstrap_token = bootstrap_token
        else:
            self.bootstrap_token = secrets.token_urlsafe(32)
        self.ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._sessions: Dict[str, SessionRecord] = {}
        self._lock = threading.Lock()

    def verify_bootstrap(self, candidate: Optional[str]) -> bool:
        """Constant-time verification of the startup bootstrap token."""
        if not candidate or not isinstance(candidate, str):
            return False
        return secrets.compare_digest(candidate, self.bootstrap_token)

    def create_session(self) -> SessionRecord:
        """Issue a fresh CSPRNG session and CSRF token."""
        now = self._clock()
        rec = SessionRecord(
            session_id=secrets.token_urlsafe(32),
            csrf_token=secrets.token_urlsafe(32),
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._prune_locked(now)
            if len(self._sessions) >= MAX_ACTIVE_SESSIONS:
                oldest = min(
                    self._sessions.values(), key=lambda r: r.expires_at
                )
                self._sessions.pop(oldest.session_id, None)
            self._sessions[rec.session_id] = rec
        return rec

    def _prune_locked(self, now: float) -> None:
        expired = [
            sid for sid, rec in self._sessions.items() if rec.expires_at <= now
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_session(
        self, session_id: Optional[str]
    ) -> Optional[SessionRecord]:
        """Return active unexpired SessionRecord (and slide TTL) or None."""
        if not session_id or not isinstance(session_id, str):
            return None
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            for sid, rec in self._sessions.items():
                if secrets.compare_digest(sid, session_id):
                    rec.expires_at = now + self.ttl_seconds
                    return rec
        return None

    def verify_session(self, session_id: Optional[str]) -> bool:
        """Check whether `session_id` is active and unexpired."""
        return self.get_session(session_id) is not None

    def verify_csrf(
        self, session_id: Optional[str], csrf_token: Optional[str]
    ) -> bool:
        """Validate `csrf_token` matches the active session's CSRF token."""
        if not session_id or not csrf_token:
            return False
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            for sid, rec in self._sessions.items():
                if secrets.compare_digest(sid, session_id):
                    return secrets.compare_digest(rec.csrf_token, csrf_token)
        return False

    def revoke_session(self, session_id: Optional[str]) -> None:
        """Invalidate an active session on logout."""
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = 240,
        window_seconds: float = 60.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) > 4096:
                stale = [
                    k
                    for k, q in self._hits.items()
                    if not q or q[-1] <= cutoff
                ]
                for k in stale:
                    del self._hits[k]
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return False, retry
            bucket.append(now)
            return True, 0


def security_headers_for_path(
    path: str, *, tls_enabled: bool = False
) -> Dict[str, str]:
    """Return mandatory security response headers."""
    headers = {
        "Content-Security-Policy": _CSP_POLICY,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Permissions-Policy": (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        ),
        "Referrer-Policy": "no-referrer",
    }
    if path.startswith("/api/"):
        headers["Cache-Control"] = "no-store"
    if tls_enabled:
        headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )
    return headers


def redact_log_line(
    line: str, extra_secrets: Optional[list[str]] = None
) -> str:
    """Redact credential environment values from live log/SSE text."""
    if not isinstance(line, str) or not line:
        return ""
    redacted = redact_text(line)
    if extra_secrets:
        for secret in sorted(set(extra_secrets), key=len, reverse=True):
            if secret and secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
    # Redact any session token or bootstrap token if explicitly exported
    for env_key in ("GBENCH_WEB_TOKEN", "GBENCH_WEB_AUTH_TOKEN"):
        val = os.environ.get(env_key)
        if val and val in redacted:
            redacted = redacted.replace(val, "[REDACTED]")
    return str(redacted)
