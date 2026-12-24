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

"""Static regression tests for Dockerfile non-root permissions under restrictive host umasks.

Under hosts with `umask 027`, tracked repo files have mode `0640` (`-rw-r-----`).
Docker `COPY` preserves host permission bits verbatim, so any container running as a
non-root UID (`USER 65534:65534`, `USER gbench`, `docker run --user <uid>:<gid>`, or
`setpriv --reuid=...`) hits `[Errno 13] Permission denied` unless a *later* `RUN`
instruction grants world-read (`chmod a+rX`, `chmod 0644`/`0755`, or `chown -R`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Non-root Dockerfiles and the runtime-accessed COPY destinations they must make readable
# by non-root users in a RUN instruction *after* the corresponding COPY.
NONROOT_RUNTIME_TARGETS: List[Tuple[str, List[str]]] = [
    ("gbench/docker/mini_swe_agent_v2.Dockerfile", ["/opt/gbench/mini_swe_agent_v2_run.py"]),
    ("gbench/docker/mswe_agent.Dockerfile", ["/opt/gbench/mswe_agent_run.py"]),
    ("gbench/docker/api_bank.Dockerfile", ["/opt/api_bank/api_bank_translate_worker.py"]),
    ("docker/tau2.Dockerfile", ["/opt/srt/package.json", "/opt/srt/package-lock.json"]),
    ("gbench/docker/cyberseceval.Dockerfile", ["/opt/cyberseceval/cyberseceval_icd_worker.py"]),
    (
        "docker/quality.Dockerfile",
        [
            "/opt/gbench/quality_entrypoint.sh",
            "/opt/gbench/quality_relay_forwarder.py",
            "/opt/gbench/gemmaclaw_patches.json",
            "/opt/gbench/quality_npm_cache.mjs",
        ],
    ),
    ("deploy/Dockerfile", ["/app/gbench"]),
    ("deploy/Dockerfile.cli", ["/app/gbench"]),
]

# Non-root Dockerfiles whose COPY targets are strictly build-time-only (never read by the
# runtime non-root user).
BUILD_TIME_ONLY_NONROOT_ALLOWLIST = frozenset({
    "docker/bigcodebench.Dockerfile",
})

_WORLD_READ_CHMOD_RE = re.compile(
    r"\bchmod\b[^\n;&|]*(?:\b0?[67][4567][4567]\b|[ao]\+r|\ba\+rX\b|\ba\+rwX\b|\bo\+r\b)"
)


def _parse_instructions(text: str) -> List[Tuple[str, str]]:
    """Join Dockerfile backslash continuations and return `(KEYWORD, body)` pairs."""
    instructions: List[Tuple[str, str]] = []
    buf: List[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("#") and buf:
            continue
        if raw.rstrip().endswith("\\"):
            buf.append(raw.rstrip()[:-1])
            continue
        buf.append(raw)
        joined = " ".join(part.strip() for part in buf if part.strip())
        buf = []
        parts = joined.split(None, 1)
        if parts:
            instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    if buf:
        joined = " ".join(part.strip() for part in buf if part.strip())
        parts = joined.split(None, 1)
        if parts:
            instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return instructions


def _path_parents(dest: str) -> List[str]:
    p = Path(dest.rstrip("/"))
    out = [str(p)]
    for parent in p.parents:
        s = str(parent)
        if s and s != "/":
            out.append(s)
    return out


_SHELL_SEG_SPLIT_RE = re.compile(r"(?:&&|\|\||[;|\n])")


def _run_fixes_permissions(run_body: str, dest: str, runtime_user: str | None) -> bool:
    parents = _path_parents(dest)
    for seg in _SHELL_SEG_SPLIT_RE.split(run_body):
        seg = seg.strip()
        if not seg:
            continue
        # Check chmod with world-read bits targeting dest directly or a parent dir via -R
        # within the SAME shell command segment.
        if _WORLD_READ_CHMOD_RE.search(seg):
            if dest in seg:
                return True
            if "-R" in seg and any(parent in seg for parent in parents):
                return True
        # Check chown -R <runtime_user> targeting dest or parent dir within the SAME segment.
        if runtime_user and re.search(r"\bchown\b", seg) and "-R" in seg and runtime_user in seg:
            if any(parent in seg for parent in parents):
                return True
    return False


def _runtime_user_of(instructions: List[Tuple[str, str]]) -> str | None:
    user = None
    for kw, body in instructions:
        if kw == "USER":
            u = body.strip().split(":", 1)[0]
            if u not in ("root", "0"):
                user = u
            else:
                user = None
    return user


def _all_eval_dockerfiles() -> List[Path]:
    paths: List[Path] = []
    for base in (REPO_ROOT / "docker", REPO_ROOT / "gbench" / "docker"):
        if base.is_dir():
            paths.extend(sorted(base.glob("*.Dockerfile")))
    return paths


@pytest.mark.parametrize("rel_path,targets", NONROOT_RUNTIME_TARGETS)
def test_nonroot_dockerfile_runtime_copies_are_world_readable_after_copy(rel_path, targets):
    df_path = REPO_ROOT / rel_path
    text = df_path.read_text(encoding="utf-8")
    instructions = _parse_instructions(text)
    runtime_user = _runtime_user_of(instructions)

    for target in targets:
        # Locate the last COPY instruction that populates `target` (exact match or parent dir).
        copy_idx = None
        for idx, (kw, body) in enumerate(instructions):
            if kw != "COPY":
                continue
            tokens = [t for t in body.split() if not t.startswith("--")]
            if len(tokens) < 2:
                continue
            srcs = tokens[:-1]
            dest = tokens[-1]
            # Handle relative dest under WORKDIR (e.g. deploy/Dockerfile `COPY gbench ./gbench`).
            if dest.startswith("./"):
                dest = "/app/" + dest[2:]
            target_name = Path(target).name
            if target == dest or target == dest.rstrip("/"):
                copy_idx = idx
            elif dest.endswith("/") and target.startswith(dest) and any(
                Path(s).name == target_name for s in srcs
            ):
                copy_idx = idx
            elif not dest.endswith("/") and target.startswith(dest + "/"):
                copy_idx = idx
        assert copy_idx is not None, f"{rel_path}: expected COPY populating {target}"

        fixed_after = any(
            _run_fixes_permissions(body, target, runtime_user)
            for kw, body in instructions[copy_idx + 1 :]
            if kw == "RUN"
        )
        assert fixed_after, (
            f"{rel_path}: {target} is COPYed at instruction {copy_idx} without a subsequent "
            "RUN chmod (a+rX/0644/0755) or chown -R for non-root execution under umask 027."
        )


def test_autodiscovered_nonroot_user_dockerfiles_have_permissions_or_allowlist():
    known_paths = {p for p, _ in NONROOT_RUNTIME_TARGETS} | set(BUILD_TIME_ONLY_NONROOT_ALLOWLIST)
    for df in _all_eval_dockerfiles():
        rel = df.relative_to(REPO_ROOT).as_posix()
        instructions = _parse_instructions(df.read_text(encoding="utf-8"))
        user = _runtime_user_of(instructions)
        has_copy = any(kw == "COPY" for kw, _ in instructions)
        if user and has_copy:
            assert rel in known_paths, (
                f"{rel} sets non-root USER {user!r} and uses COPY, but is not covered by "
                "NONROOT_RUNTIME_TARGETS or BUILD_TIME_ONLY_NONROOT_ALLOWLIST."
            )


def test_no_copy_chmod_flag_in_legacy_builder_dockerfiles():
    """`COPY --chmod=` fails under legacy Docker builder (`DOCKER_BUILDKIT=0`) and breaks
    pinned literal `COPY` checks; use `RUN chmod` instead."""
    dockerfiles = list(_all_eval_dockerfiles())
    deploy_df = REPO_ROOT / "deploy" / "Dockerfile"
    if deploy_df.is_file():
        dockerfiles.append(deploy_df)
    for df in dockerfiles:
        text = df.read_text(encoding="utf-8")
        if text.lstrip().startswith("# syntax="):
            continue
        assert not re.search(r"^\s*COPY\b[^\n]*--chmod=", text, re.M | re.I), (
            f"{df.relative_to(REPO_ROOT)} uses `COPY --chmod=`; use `RUN chmod` for legacy "
            "Docker builder compatibility."
        )


def test_run_fixes_permissions_rejects_cross_segment_false_positives():
    """Unrelated chmod in an earlier shell segment must not mask an un-chmodded COPY target."""
    assert not _run_fixes_permissions(
        "chmod a+r /etc/apt/keyrings/docker.asc && grep -q foo /opt/gbench/mswe_agent_run.py",
        "/opt/gbench/mswe_agent_run.py",
        None,
    )
    assert not _run_fixes_permissions(
        "chmod a+r /unrelated && ls -R /opt/gbench",
        "/opt/gbench/mswe_agent_run.py",
        None,
    )
    assert _run_fixes_permissions(
        "chmod -R a+rX,go-w /opt/gbench && ls /tmp",
        "/opt/gbench/mswe_agent_run.py",
        None,
    )


def test_nonroot_dockerfiles_avoid_bare_chmod_plus_x_and_stay_ascii():
    """`chmod +x` on a `0640` host file produces `0751` (missing `o+r`); require explicit mode."""
    for rel_path, _ in NONROOT_RUNTIME_TARGETS:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert not re.search(r"\bchmod\s+\+x\b", text), (
            f"{rel_path} uses bare `chmod +x` instead of `chmod 0755` / `chmod a+rx`."
        )
    for rel_path in (
        "gbench/docker/mini_swe_agent_v2.Dockerfile",
        "gbench/docker/mswe_agent.Dockerfile",
        "gbench/docker/api_bank.Dockerfile",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert text.isascii(), f"{rel_path} must remain 7-bit ASCII."
