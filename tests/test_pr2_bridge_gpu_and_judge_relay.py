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

"""Regression tests for PR 2:
- Bug #8: dynamic Docker bridge gateway detection in `swe_bench_pro` (and `wildclawbench`)
- Bug #14: Docker NVIDIA GPU preflight in `terminal_bench_4` (including `run_terminal_bench_4`)
- Bug #18: `GeminiRelay.native_base_url` + fail-closed verifier accounting in Harbor LLM-judge suites
"""

from __future__ import annotations

import http.server
import json
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

import pytest

from gbench.runners.eval_suites import (
    chartography as CH,
    complex_constraints as CC,
    gemini_relay as GR,
    swe_atlas_qna as SAQ,
    swe_bench_pro as SBP,
    terminal_bench as TB,
    terminal_bench_4 as TB4,
    wildclawbench as WC,
)


# ---------------------------------------------------------------------------
# Bug #8: Dynamic Docker bridge gateway resolution
# ---------------------------------------------------------------------------

def test_swe_bench_pro_forwarder_host_uses_bridge_gateway_override_and_fallback(monkeypatch):
    monkeypatch.delenv("GBENCH_SWE_BENCH_PRO_TASK_HOST", raising=False)
    monkeypatch.setattr(SBP.swe_agentic, "bridge_gateway", lambda: ("172.28.0.1", ""))
    assert SBP.forwarder_host() == "172.28.0.1"

    # Fallback to 172.17.0.1 when docker network inspect fails (offline / no Docker).
    monkeypatch.setattr(SBP.swe_agentic, "bridge_gateway", lambda: (None, "docker not running"))
    assert SBP.forwarder_host() == "172.17.0.1"

    # Explicit env override wins without calling bridge_gateway().
    called = []
    monkeypatch.setenv("GBENCH_SWE_BENCH_PRO_TASK_HOST", "10.99.0.1")
    monkeypatch.setattr(
        SBP.swe_agentic,
        "bridge_gateway",
        lambda: called.append(True) or ("172.28.0.1", ""),
    )
    assert SBP.forwarder_host() == "10.99.0.1"
    assert called == []


def test_wildclawbench_proxy_host_autodetects_custom_bridge_gateway_and_falls_back(monkeypatch):
    monkeypatch.delenv("GBENCH_WILDCLAWBENCH_TASK_HOST", raising=False)
    monkeypatch.setattr(WC, "_network_gateways", lambda net: ["172.28.0.1"] if net == "bridge" else [])
    assert WC._proxy_host("bridge") == "172.28.0.1"
    assert WC._proxy_host("") == "172.28.0.1"
    assert WC._proxy_host("custom_no_gw") == "172.17.0.1"
    assert WC._proxy_host("host") == "127.0.0.1"

    # Dual-stack network listing IPv6 first must still prefer IPv4 for AF_INET proxy server.
    monkeypatch.setattr(WC, "_network_gateways", lambda net: ["fd00::1", "172.28.0.1"])
    assert WC._proxy_host("bridge") == "172.28.0.1"

    # Restore single-gateway stub for explicit TASK_HOST validation checks.
    monkeypatch.setattr(WC, "_network_gateways", lambda net: ["172.28.0.1"] if net == "bridge" else [])

    # Explicit TASK_HOST still validated against gateways.
    monkeypatch.setenv("GBENCH_WILDCLAWBENCH_TASK_HOST", "172.28.0.1")
    assert WC._proxy_host("bridge") == "172.28.0.1"
    monkeypatch.setenv("GBENCH_WILDCLAWBENCH_TASK_HOST", "192.0.2.99")
    with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
        WC._proxy_host("bridge")


# ---------------------------------------------------------------------------
# Bug #14: terminal_bench_4 Docker NVIDIA GPU preflight
# ---------------------------------------------------------------------------

def test_terminal_bench_4_gpu_preflight_passes_when_probe_exits_0(monkeypatch):
    monkeypatch.setenv(TB4.CPU_ONLY_ENV, "0")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-must-be-stripped")
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    seen: List[Tuple[List[str], Dict[str, Any]]] = []

    def fake_run(cmd, **kw):
        seen.append((list(cmd), dict(kw)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(TB4.subprocess, "run", fake_run)
    ok, reason = TB4.check_terminal_bench_4_prerequisites()
    assert ok is True and reason == ""
    assert len(seen) == 1
    cmd, kw = seen[0]
    assert "--gpus" in cmd
    assert "driver=nvidia,count=1" in cmd
    assert "--entrypoint" in cmd and "true" in cmd
    assert "--pull" in cmd and "never" in cmd
    assert "--network" in cmd and "none" in cmd
    assert "--name" in cmd
    assert kw.get("stdin") is subprocess.DEVNULL
    assert "GEMINI_API_KEY" not in (kw.get("env") or {})


def test_terminal_bench_4_gpu_preflight_fails_closed_with_actionable_remediation(monkeypatch):
    monkeypatch.delenv(TB4.CPU_ONLY_ENV, raising=False)
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    monkeypatch.setattr(
        TB4.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd,
            125,
            stdout="",
            stderr=(
                "Run 'docker run --help' for more information.\n"
                'docker: Error response from daemon: could not select device driver "nvidia" with capabilities: [[gpu]].'
            ),
        ),
    )
    ok, reason = TB4.check_terminal_bench_4_prerequisites()
    assert ok is False
    assert "nvidia-container-toolkit" in reason
    assert "GBENCH_TB4_CPU_ONLY=1" in reason
    assert 'could not select device driver "nvidia"' in reason
    assert "Run 'docker" not in reason

    # Empty stderr/stdout falls back cleanly to exit code.
    monkeypatch.setattr(
        TB4.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 127, stdout="", stderr=""),
    )
    ok_empty, reason_empty = TB4.check_terminal_bench_4_prerequisites()
    assert ok_empty is False
    assert "exit code 127" in reason_empty


def test_terminal_bench_4_gpu_preflight_handles_timeout_and_oserror(monkeypatch):
    monkeypatch.delenv(TB4.CPU_ONLY_ENV, raising=False)
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    reaped: List[List[str]] = []

    def raise_timeout(cmd, **kw):
        if cmd[:2] == ["docker", "rm"]:
            reaped.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(TB4.subprocess, "run", raise_timeout)
    ok, reason = TB4.check_terminal_bench_4_prerequisites()
    assert ok is False
    assert "GBENCH_TB4_CPU_ONLY=1" in reason
    assert len(reaped) == 1 and reaped[0][:3] == ["docker", "rm", "-f"]
    assert reaped[0][3].startswith("gbench-tb4-gpu-probe-")

    def raise_oserr(cmd, **kw):
        raise OSError("docker exec failed")

    monkeypatch.setattr(TB4.subprocess, "run", raise_oserr)
    ok2, reason2 = TB4.check_terminal_bench_4_prerequisites()
    assert ok2 is False
    assert "nvidia-container-toolkit" in reason2


def test_terminal_bench_4_cpu_only_skips_gpu_probe(monkeypatch):
    monkeypatch.setenv(TB4.CPU_ONLY_ENV, "1")
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    monkeypatch.setattr(
        TB4.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("GPU probe must not run in CPU-only mode")),
    )
    assert TB4.check_terminal_bench_4_prerequisites() == (True, "")


def test_run_terminal_bench_4_enforces_gpu_preflight_before_harbor(monkeypatch):
    monkeypatch.delenv(TB4.CPU_ONLY_ENV, raising=False)
    monkeypatch.setattr(
        TB4,
        "check_terminal_bench_4_prerequisites",
        lambda: (False, "Docker cannot allocate an NVIDIA GPU; set GBENCH_TB4_CPU_ONLY=1"),
    )
    monkeypatch.setattr(
        TB,
        "run_harbor_suite",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run_harbor_suite must not be called")),
    )
    with pytest.raises(RuntimeError, match=r"\[INFRA REQUIRED\].*GBENCH_TB4_CPU_ONLY=1"):
        TB4.run_terminal_bench_4("m", "http://127.0.0.1:8000/v1")


# ---------------------------------------------------------------------------
# Bug #18 Part A: Live loopback GeminiRelay.native_base_url + LiteLLM URL contract
# ---------------------------------------------------------------------------

def test_gemini_relay_native_base_url_matches_litellm_path_and_refuses_bare_models(monkeypatch):
    received: List[Dict[str, Any]] = []

    class _StubUpstream(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length)
            received.append({
                "path": self.path,
                "api_key": self.headers.get("x-goog-api-key"),
                "body": body.decode("utf-8", errors="replace"),
            })
            payload = json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    up_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    real_key = "AIza" + "SyFakeRealKeyForLoopbackContractTest123456"
    monkeypatch.setenv("GEMINI_API_KEY", real_key)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.setenv("GEMINI_OPENAI_BASE_URL", f"http://127.0.0.1:{up_port}/v1beta/openai")
    monkeypatch.setattr(GR, "_check_bind_host", lambda h: h)

    relay = GR.GeminiRelay("complex_constraints", "127.0.0.1").start()
    try:
        assert relay.native_base_url == f"{relay.origin}/v1beta"
        assert not relay.native_base_url.endswith("/")

        # 1. LiteLLM native generateContent URL built from GEMINI_API_BASE=relay.native_base_url -> 200.
        for suffix in (
            "/models/gemini-3.8-flash:generateContent",
            "/models/gemini-3.8-flash:streamGenerateContent?alt=sse",
        ):
            req = urllib.request.Request(
                f"{relay.native_base_url}{suffix}",
                data=b'{"contents":[]}',
                headers={"Content-Type": "application/json", "x-goog-api-key": relay.placeholder},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200

        assert len(received) == 2
        assert received[0]["path"] == "/v1beta/models/gemini-3.8-flash:generateContent"
        assert received[1]["path"] == "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
        assert all(r["api_key"] == real_key for r in received)

        # 2. Bare origin (/models/...) and double-slash (/v1beta//models/...) -> 403 refused.
        for bad_url in (
            f"{relay.origin}/models/gemini-3.8-flash:generateContent",
            f"{relay.native_base_url}//models/gemini-3.8-flash:generateContent",
        ):
            req = urllib.request.Request(
                bad_url,
                data=b'{"contents":[]}',
                headers={"Content-Type": "application/json", "x-goog-api-key": relay.placeholder},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as ei:
                urllib.request.urlopen(req, timeout=5)
            assert ei.value.code == 403
    finally:
        relay.stop()
        srv.shutdown()
        srv.server_close()

    rec = relay.record()
    refused_paths = {x["path"] for x in rec["requests_refused"]}
    assert "/models/gemini-3.8-flash:generateContent" in refused_paths
    assert "/v1beta//models/gemini-3.8-flash:generateContent" in refused_paths


# ---------------------------------------------------------------------------
# Bug #18 Part B: Fail-closed Harbor LLM-judge relay accounting & shard merge
# ---------------------------------------------------------------------------

def _make_harbor_result(traces: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
    total = len(traces)
    correct = sum(1 for t in traces if t.get("passed"))
    base: Dict[str, Any] = {
        "eval_name": "complex_constraints",
        "sample_traces": traces,
        "total_questions": total,
        "effective_n": total,
        "correct_answers": correct,
        "accuracy": round(100.0 * correct / total, 2) if total else None,
        "failed_requests": 0,
        "parse_failures": 0,
        "attempts": {"attempts_requested": 1, "attempts_per_sample": 1, "source": "default"},
        "category_accuracy": {},
        "selected_tasks": [t["task_name"] for t in traces],
        "expected_trials": total,
        "harbor_returncode": 0,
        "harness_errors": {},
        "harness_error_trials": [],
        "partial": False,
        "setting_deviations": [],
        "leaderboard_comparable": True,
        "leaderboard_comparable_reason": "full canonical run",
        "status": "success",
        "status_reason": None,
        "duration_s": 10.0,
    }
    base.update(extra)
    return base


def _trial(name: str, reward: Any, exc: Any = None, cat: str = "general") -> Dict[str, Any]:
    passed = bool(reward is not None and float(reward) >= 1.0)
    return {
        "trial_name": f"{name}__0",
        "task_name": name,
        "sample_key": f"task:{name}",
        "attempt_idx": 0,
        "category": cat,
        "reward": reward,
        "passed": passed,
        "is_correct": passed,
        "exception": exc,
    }


def test_finalize_judge_relay_wave4_think_replay_fails_closed():
    res = _make_harbor_result([
        _trial("t1", None, "RewardFileNotFoundError"),
        _trial("t2", None, "RewardFileNotFoundError"),
    ])
    relay_rec = {
        "calls": [],
        "requests_relayed": 0,
        "requests_rejected": 0,
        "requests_refused": [{"method": "POST", "path": "/models/gemini-3.8-flash:generateContent", "requests": 2}],
        "harness_errors": {},
        "requests_over_limits": {},
    }
    with pytest.raises(RuntimeError, match=r"\[INFRA REQUIRED\].*refused request"):
        TB.finalize_judge_relay_result(
            res, relay_rec, suite_name="complex_constraints", docs_url=CC.DOCS_URL
        )


def test_finalize_judge_relay_wave4_nothink_agent_timeout_plus_refused_fails_closed():
    # Trap 1: Harbor runs verifier even after AgentTimeoutError; must NOT publish 0.0% on Trial 1!
    res = _make_harbor_result([
        _trial("t1", None, "AgentTimeoutError"),
        _trial("t2", None, "RewardFileNotFoundError"),
    ])
    relay_rec = {
        "calls": [],
        "requests_relayed": 0,
        "requests_rejected": 0,
        "requests_refused": [{"method": "POST", "path": "/models/gemini-3.8-flash:generateContent", "requests": 2}],
        "harness_errors": {},
        "requests_over_limits": {},
    }
    with pytest.raises(RuntimeError, match=r"\[INFRA REQUIRED\].*Gemini judge relay failed"):
        TB.finalize_judge_relay_result(
            res, relay_rec, suite_name="complex_constraints", docs_url=CC.DOCS_URL
        )


@pytest.mark.parametrize(
    "relay_rec",
    [
        # 100% upstream 503 outage
        {"calls": [], "requests_rejected": 0, "requests_refused": [], "harness_errors": {"gemini_http_503": 2}},
        # 100% 401 unauthorized with 0 succeeded calls
        {"calls": [], "requests_rejected": 2, "requests_refused": [], "harness_errors": {}},
        # Firewall / broken-rewardkit blackhole (0 calls ever reached relay)
        {"calls": [], "requests_rejected": 0, "requests_refused": [], "harness_errors": {}},
    ],
)
def test_finalize_judge_relay_outage_401_and_blackhole_fail_closed(relay_rec):
    res = _make_harbor_result([
        _trial("t1", None, "RewardFileNotFoundError"),
        _trial("t2", None, "RewardFileNotFoundError"),
    ])
    with pytest.raises(RuntimeError, match=r"\[INFRA REQUIRED\]"):
        TB.finalize_judge_relay_result(
            res, relay_rec, suite_name="chartography", docs_url=CH.DOCS_URL
        )


def test_finalize_judge_relay_partial_outage_excludes_unscored_and_marks_completed_with_errors():
    res = _make_harbor_result([
        _trial("t1", 1.0, None),
        _trial("t2", None, "RewardFileNotFoundError"),
    ])
    relay_rec = {
        "calls": [{"status": "200", "requests": 1}],
        "requests_rejected": 0,
        "requests_refused": [],
        "harness_errors": {"gemini_http_503": 1},
        "requests_over_limits": {},
    }
    out = TB.finalize_judge_relay_result(
        res, relay_rec, suite_name="complex_constraints", docs_url=CC.DOCS_URL
    )
    assert out["status"] == "completed_with_errors"
    assert out["total_questions"] == 1
    assert out["correct_answers"] == 1
    assert out["accuracy"] == 100.0
    assert out["failed_requests"] == 1
    assert out["harness_errors"] == {"judge_relay": 1}
    assert out["leaderboard_comparable"] is False
    assert "full canonical run" not in out["leaderboard_comparable_reason"]


def test_finalize_judge_relay_recovered_error_keeps_scores_but_flags_completed_with_errors():
    res = _make_harbor_result([
        _trial("t1", 1.0, None),
        _trial("t2", 0.0, None),
    ])
    relay_rec = {
        "calls": [{"status": "200", "requests": 2}, {"status": "503", "requests": 1}],
        "requests_rejected": 0,
        "requests_refused": [],
        "harness_errors": {"gemini_http_503": 1},
        "requests_over_limits": {},
    }
    out = TB.finalize_judge_relay_result(
        res, relay_rec, suite_name="swe_atlas_qna", docs_url=SAQ.DOCS_URL
    )
    assert out["total_questions"] == 2
    assert out["accuracy"] == 50.0
    assert out["status"] == "completed_with_errors"
    assert out["harness_errors"] == {"judge_relay": 1}
    assert out["leaderboard_comparable"] is False


def test_finalize_judge_relay_allows_legitimate_deterministic_zero_and_empty_shard():
    # Explicit numeric reward == 0.0 (not None) is a genuine 0.0% model score, NOT a blackhole.
    res = _make_harbor_result([_trial("t1", 0.0, None), _trial("t2", 0.0, None)])
    relay_rec = {"calls": [], "requests_rejected": 0, "requests_refused": [], "harness_errors": {}}
    out = TB.finalize_judge_relay_result(
        res, relay_rec, suite_name="swe_atlas_qna", docs_url=SAQ.DOCS_URL
    )
    assert out["status"] == "success"
    assert out["accuracy"] == 0.0
    assert out["harness_errors"] == {}

    # Empty shard passes through untouched.
    empty = _make_harbor_result([], empty_shard=True)
    out_empty = TB.finalize_judge_relay_result(
        empty, relay_rec, suite_name="complex_constraints", docs_url=CC.DOCS_URL
    )
    assert out_empty["empty_shard"] is True


def test_merge_harbor_shards_preserves_judge_relay_harness_errors():
    s1 = _make_harbor_result([_trial("t1", 1.0, None)], shard="1/2")
    s2_raw = _make_harbor_result(
        [_trial("t2", 1.0, None), _trial("t3", None, "RewardFileNotFoundError")],
        shard="2/2",
    )
    s2 = TB.finalize_judge_relay_result(
        s2_raw,
        {
            "calls": [{"status": "200", "requests": 1}],
            "requests_rejected": 0,
            "requests_refused": [],
            "harness_errors": {"gemini_http_503": 1},
        },
        suite_name="complex_constraints",
        docs_url=CC.DOCS_URL,
    )
    merged = TB.merge_harbor_shards(
        [s1, s2], suite_name="complex_constraints", full_task_count=3, default_trials=1
    )
    assert merged["harness_errors"] == {"judge_relay": 1}
    assert merged["status"] == "completed_with_errors"
    assert merged["leaderboard_comparable"] is False
    assert "judge relay" in (merged["status_reason"] or "").lower()
    assert merged["total_questions"] == 2
    assert merged["accuracy"] == 100.0
