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

"""Regression tests for CLI, perf, SpecDec, quality, and eval runner fixes."""

from __future__ import annotations

import asyncio
import fcntl
import importlib.util
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from gbench import cli, smoke
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.runners import quality as quality_mod
from gbench.runners import serving as serving_mod
from gbench.runners import specdec as specdec_mod
from gbench.runners import stress as stress_mod
from gbench.runners.eval_suites import agents_last_exam as ale_mod
from gbench.runners.eval_suites import audio_common
from gbench.runners.eval_suites import swe_lancer as sl_mod
from gbench.utils import process_groups

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# SpecDec: delta.reasoning TTFT/TPOT, bare --specdec, and endpoint lock
# ---------------------------------------------------------------------------


def test_specdec_stream_counts_delta_reasoning_without_polluting_reply(
    monkeypatch,
):
    lines = [
        b'data: {"choices":[{"delta":{"reasoning":"step 1 "}}]}\n',
        b'data: {"choices":[{"delta":{"reasoning":"step 2"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"final"}}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":10,'
        b'"completion_tokens":3}}\n',
        b"data: [DONE]\n",
    ]
    clock = iter([1.0, 1.05, 1.25])  # t_start, t_first (reasoning!), t_end

    class _FakeContent:
        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for ln in lines:
                yield ln

    class _FakeResp:
        status = 200
        content = _FakeContent()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

    class _FakeSession:
        def post(self, *_a, **_kw):
            return _FakeResp()

    monkeypatch.setattr(specdec_mod.time, "perf_counter", lambda: next(clock))
    rec = asyncio.run(
        specdec_mod._run_streaming_turn(
            _FakeSession(),
            "http://127.0.0.1:9/v1/chat/completions",
            "org/m",
            [{"role": "user", "content": "hi"}],
            max_tokens=64,
            temperature=1.0,
            headers={},
            thinking=True,
        )
    )
    assert rec["reply"] == "final"
    assert rec["ttft_ms"] == pytest.approx(50.0)
    assert rec["e2e_ms"] == pytest.approx(250.0)
    assert rec["tpot_ms"] == pytest.approx(100.0)
    assert rec["output_tokens"] == 3


def test_bare_specdec_selects_specdec_only_unless_preset_or_perf_explicit():
    parser = cli.create_parser()
    bare = parser.parse_args(["--specdec", "--models", "org/m"])
    assert bare.preset == "default"
    assert cli._specdec_only(bare) is True
    assert cli._benchmark_mode(bare) == "specdec only"

    with_preset = parser.parse_args(
        ["--specdec", "--preset", "default", "--models", "org/m"]
    )
    assert cli._specdec_only(with_preset) is False

    with_serving = parser.parse_args(
        ["--specdec", "--serving-only", "--models", "org/m"]
    )
    assert cli._specdec_only(with_serving) is False

    with_stress = parser.parse_args(
        ["--specdec", "--stress-test", "--models", "org/m"]
    )
    assert cli._specdec_only(with_stress) is False


def test_cli_num_prompts_wires_to_num_prompts_throughput():
    parser = cli.create_parser()
    args = parser.parse_args(
        ["--throughput-only", "--num-prompts", "20", "--models", "org/m"]
    )
    cfg = cli.get_config_from_args(args)
    assert cfg.num_prompts == 20
    assert cfg.num_prompts_throughput == 20


def test_cli_specdec_holds_exclusive_endpoint_lock():
    import inspect

    src = inspect.getsource(cli._run)
    idx = src.index("if run_specdec:")
    block = src[idx:idx + 600]
    assert "with _endpoint_hold(exclusive=True):" in block


# ---------------------------------------------------------------------------
# Serving: --dataset hf Namespace & --eval-max-soft-tokens
# ---------------------------------------------------------------------------


def test_serving_hf_dataset_populates_required_vllm_namespace_attrs(
    monkeypatch,
):
    captured = {}

    def _fake_get_samples(ns, tok):
        captured["ns"] = ns
        return []

    fake_ds = types.ModuleType("vllm.benchmarks.datasets")
    fake_ds.get_samples = _fake_get_samples
    monkeypatch.setitem(sys.modules, "vllm.benchmarks.datasets", fake_ds)
    monkeypatch.setattr(
        "gbench.utils.safe_get_tokenizer", lambda *_a, **_kw: object()
    )

    cfg = BenchmarkConfig(
        dataset="hf",
        dataset_path="lmarena-ai/VisionArena-Chat",
        output_lengths=[64],
    )
    runner = serving_mod.ServingBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    reqs, _tok = runner._generate_sample_requests(model, ModelFormat.HF, 4)
    assert reqs == []
    ns = captured["ns"]
    assert ns.backend == "openai-chat"
    assert ns.hf_split is None
    assert ns.hf_output_len == 64
    assert ns.no_stream is False
    assert hasattr(ns, "trust_remote_code")
    assert hasattr(ns, "enable_multimodal_chat")
    assert ns.bfcl_categories is None
    assert ns.asr_min_audio_len_sec is None
    assert ns.blazedit_min_distance is None


def test_serving_eval_max_soft_tokens_adds_trust_request_mm_kwargs_once():
    cfg = BenchmarkConfig(eval_max_soft_tokens=280)
    runner = serving_mod.ServingBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    cmd = runner.build_server_cmd(model, ModelFormat.HF, context="native")
    assert cmd.count("--trust-request-mm-kwargs") == 1

    cfg2 = BenchmarkConfig(
        eval_max_soft_tokens=280,
        vllm_serve_args=["--trust-request-mm-kwargs"],
    )
    cmd2 = serving_mod.ServingBenchmarkRunner(cfg2).build_server_cmd(
        model, ModelFormat.HF, context="native"
    )
    assert cmd2.count("--trust-request-mm-kwargs") == 1

    perf_cmd = runner.build_server_cmd(model, ModelFormat.HF, context="perf")
    assert "--trust-request-mm-kwargs" not in perf_cmd


# ---------------------------------------------------------------------------
# Stress: inconsistent-bracket upper-bound re-probe
# ---------------------------------------------------------------------------


def test_stress_certify_reprobes_hi_only_when_inconsistent(monkeypatch):
    cfg = BenchmarkConfig(stress_certify="always")
    runner = stress_mod.StressTestRunner(cfg)
    runner.max_qps = 100.0
    runner._probe_e2e_ms = 100.0
    runner._last_pass_p90_s = 0.1
    probed = []

    def _fake_verdict(rate, _m, _f, min_n=None, cache=None):
        probed.append(rate)
        if cache is not None:
            cache[rate] = {"request_rate_qps": rate}
        return "pass" if rate < 4.444 else "fail"

    monkeypatch.setattr(runner, "_point_verdict", _fake_verdict)
    monkeypatch.setattr(runner, "_probe_cost_min", lambda *_a: 0.1)
    monkeypatch.setattr(runner, "_min_down_qps", lambda: 0.1)
    monkeypatch.setattr(runner, "_certify_n", lambda: 1099)

    # Consistent repeats: hi=4.444 is not re-probed.
    c_ok = runner._certify_knee(
        None, None, {"pass": 2.222, "fail": 4.444}, consistent=True
    )
    assert c_ok["certified"] is True
    assert 4.444 not in probed

    # Inconsistent repeats: hi=4.444 IS re-probed and confirmed failing.
    probed.clear()
    c_inc = runner._certify_knee(
        None, None, {"pass": 2.222, "fail": 4.444}, consistent=False
    )
    assert c_inc["certified"] is True
    assert 4.444 in probed
    assert c_inc["upper_bound_certified"] is True


# ---------------------------------------------------------------------------
# Audio probe: recognized by smoke.is_probe()
# ---------------------------------------------------------------------------


def test_audio_capability_probe_is_one_token_with_temperature(monkeypatch):
    seen = {}

    def _fake_post(_url, json=None, **_kw):
        seen["payload"] = json
        return SimpleNamespace(
            status_code=200,
            text='{"choices":[{"message":{"content":"OK"}}]}',
            json=lambda: {"choices": [{"message": {"content": "OK"}}]},
        )

    monkeypatch.setattr(audio_common.requests, "post", _fake_post)
    ok, err = audio_common.probe_audio_capability(
        "http://127.0.0.1:9/v1", "m"
    )
    assert ok is True and err == ""
    assert seen["payload"]["max_tokens"] == 1
    assert seen["payload"]["temperature"] == 0.0
    assert smoke.is_probe(seen["payload"]) is True


# ---------------------------------------------------------------------------
# MSWE-agent driver: SWEEnv.reset cleanup timeout
# ---------------------------------------------------------------------------


def test_mswe_driver_raises_reset_cleanup_no_output_timeout(monkeypatch):
    path = REPO / "gbench/docker/mswe_agent_run.py"
    spec = importlib.util.spec_from_file_location("mswe_drv_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    calls = []

    class _FakeEnv:
        returncode = 0

        def reset(self, instance_id):
            self.communicate_with_handling(
                input="git clean -fdxq",
                error_msg="Failed to clean repository",
                timeout_duration=500,
            )
            self.communicate_with_handling(
                input="echo hi",
                error_msg="other",
            )

        def communicate_with_handling(
            self,
            input,
            error_msg,
            timeout_duration=25,
            no_output_timeout_duration=25,
            except_error_msgs=None,
        ):
            calls.append((input, timeout_duration, no_output_timeout_duration))
            return ""

        def communicate(self, *_a, **_kw):
            return ""

    fake_pkg = types.ModuleType("sweagent")
    fake_env_pkg = types.ModuleType("sweagent.environment")
    fake_swe_env = types.ModuleType("sweagent.environment.swe_env")
    fake_swe_env.SWEEnv = _FakeEnv
    fake_env_pkg.swe_env = fake_swe_env
    monkeypatch.setitem(sys.modules, "sweagent", fake_pkg)
    monkeypatch.setitem(sys.modules, "sweagent.environment", fake_env_pkg)
    monkeypatch.setitem(
        sys.modules, "sweagent.environment.swe_env", fake_swe_env
    )

    mod.install_apt_archive_fallback()
    env = _FakeEnv()
    env.reset("sveltejs__svelte-11251")
    assert calls[0] == ("git clean -fdxq", 500, 500)
    assert calls[1] == ("echo hi", 25, 25)
    # Outside reset, default 25 s stays intact.
    env.communicate_with_handling("git status", "Failed to clean repository")
    assert calls[2] == ("git status", 25, 25)


# ---------------------------------------------------------------------------
# Quality: per-scenario no_model_endpoint_calls & id fallback
# ---------------------------------------------------------------------------


def test_quality_per_scenario_no_model_calls_and_id_fallback(tmp_path):
    meta = tmp_path / "repo"
    scen_dir = meta / "qa" / "scenarios"
    scen_dir.mkdir(parents=True)
    (scen_dir / "dm.md").write_text(
        "```yaml qa-scenario\nid: dm-baseline\n"
        "title: DM baseline conversation\n```\n",
        encoding="utf-8",
    )
    cfg = BenchmarkConfig(results_dir=str(tmp_path / "out"))
    cfg.initialize()
    runner = quality_mod.QualityBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    qa_results = {
        "counts": {"total": 2, "passed": 1, "failed": 1},
        "scenarios": [
            {
                "name": "DM baseline conversation",
                "status": "fail",
                "startedAt": "2026-12-19T00:00:00Z",
                "finishedAt": "2026-12-19T00:00:15Z",
            },
            {
                "name": "Memory recall",
                "status": "pass",
                "startedAt": "2026-12-19T00:01:00Z",
                "finishedAt": "2026-12-19T00:01:10Z",
            },
        ],
    }
    from datetime import datetime, timezone

    t_mem = datetime(2026, 12, 19, 0, 1, 5, tzinfo=timezone.utc).timestamp()
    relay_report = {
        "gemini_calls": [],
        "model_endpoint_calls": [{"requests": 2, "statuses": {"200": 2}}],
        "model_call_times": [t_mem],
        "harness_errors": {},
        "harness_error_events": [],
        "refused": [],
        "rejected": 0,
    }
    outputs = {
        "scenario_summaries": {
            "dm-baseline": {
                "run": {
                    "startedAt": "2026-12-19T00:00:00Z",
                    "finishedAt": "2026-12-19T00:00:15Z",
                },
                "scenarios": [{"name": "DM baseline conversation"}],
            },
            "memory-recall": {
                "run": {
                    "startedAt": "2026-12-19T00:01:00Z",
                    "finishedAt": "2026-12-19T00:01:10Z",
                },
                "scenarios": [{"name": "Memory recall"}],
            },
        }
    }
    res = runner._score(
        model,
        ModelFormat.REMOTE,
        "deadbeef",
        qa_results,
        outputs,
        relay_report,
        meta,
        False,
        False,
        [],
        {},
        tmp_path / "out" / "q.json",
    )
    assert res["total_scenarios"] == 1
    assert res["passed_scenarios"] == 1
    assert res["failed_scenarios"] == 0
    assert res["harness_error_scenarios"] == [
        {
            "id": "dm-baseline",
            "title": "DM baseline conversation",
            "suite_status": "fail",
            "harness_errors": {"no_model_endpoint_calls": 1},
        }
    ]

    # Single-scenario run with no per-scenario summary falls back to meta_dir.
    solo_qa = {
        "counts": {"total": 1, "passed": 0, "failed": 1},
        "scenarios": [{"name": "DM baseline conversation", "status": "fail"}],
    }
    solo_relay = {**relay_report, "model_endpoint_calls": [],
                  "model_call_times": []}
    solo_res = runner._score(
        model,
        ModelFormat.REMOTE,
        "deadbeef",
        solo_qa,
        {},
        solo_relay,
        meta,
        False,
        False,
        [],
        {},
        tmp_path / "out" / "q_solo.json",
    )
    assert solo_res["harness_error_scenarios"][0]["id"] == "dm-baseline"


# ---------------------------------------------------------------------------
# swe_lancer host lock & stop cleanup; ALE preflight & cleanup; smoke registry
# ---------------------------------------------------------------------------


def test_swe_lancer_alcatraz_host_lock_serializes_and_stops(
    monkeypatch, tmp_path
):
    lock_file = str(tmp_path / "alcatraz.lock")
    monkeypatch.setattr(sl_mod, "_STOP_POLL_S", 0.02)
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = threading.Event()

    def _waiter():
        with sl_mod._alcatraz_host_lock(lock_file):
            acquired.set()

    t = threading.Thread(target=_waiter)
    t.start()
    time.sleep(0.06)
    assert not acquired.is_set()
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    t.join(timeout=5)
    assert acquired.is_set()


def test_swe_lancer_run_variant_reaps_container_on_stop_request(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(sl_mod, "_STOP_POLL_S", 0.02)
    removed = []
    terminated = []

    class _HangingProc:
        def __init__(self):
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            terminated.append(True)
            self._rc = -15

        def wait(self, timeout=None):
            if self._rc is not None:
                return self._rc
            raise subprocess.TimeoutExpired("docker", timeout or 0)

    monkeypatch.setattr(
        sl_mod.subprocess, "Popen", lambda *_a, **_kw: _HangingProc()
    )
    monkeypatch.setattr(
        sl_mod.subprocess,
        "run",
        lambda cmd, **_kw: (
            removed.append(cmd) or SimpleNamespace(returncode=0)
        ),
    )
    monkeypatch.setattr(
        process_groups, "stop_requested", lambda *_a, **_kw: (15, 0.0)
    )
    # Lock acquisition itself rejects while stop is requested; test mid-run.
    calls = {"n": 0}

    def _stop_after_lock(*_a, **_kw):
        calls["n"] += 1
        return None if calls["n"] == 1 else (15, 0.0)

    monkeypatch.setattr(process_groups, "stop_requested", _stop_after_lock)
    with pytest.raises(RuntimeError, match="stopped after stop request"):
        sl_mod._run_variant(
            "ic_swe", ["q1"], False, "m", "http://127.0.0.1:9/v1", 1,
            str(tmp_path),
        )
    assert terminated
    assert any(c[:3] == ["docker", "rm", "-f"] for c in removed)


def test_ale_preflight_checks_reference_data_and_judge(monkeypatch, tmp_path):
    data = tmp_path / "ale"
    det = data / "business_finance" / "american_option_pricing_ls" / "base"
    (det / "input").mkdir(parents=True)
    monkeypatch.setenv(ale_mod.DATA_DIR_ENV, str(data))
    monkeypatch.setenv(ale_mod.TASK_SET_ENV, "docker")
    monkeypatch.setattr(ale_mod, "_image_task_list", lambda _s: None)
    for var in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)

    labels = {
        "org.gbench.ale_commit": ale_mod.HARNESS_COMMIT,
        ale_mod.HARNESS_LABEL: ale_mod.HARNESS_VERSION,
    }
    with (
        mock.patch.object(ale_mod.shutil, "which", return_value="/bin/docker"),
        mock.patch.object(
            ale_mod.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0),
        ),
        mock.patch.object(ale_mod.os.path, "exists", return_value=True),
        mock.patch.object(
            ale_mod, "_image_labels", return_value=(True, labels)
        ),
    ):
        ok, why = ale_mod.check_agents_last_exam_prerequisites()
        assert not ok and "reference/" in why

        (det / "reference").mkdir()
        (det / "reference" / "ans.json").write_text("{}", encoding="utf-8")
        ok, why = ale_mod.check_agents_last_exam_prerequisites()
        assert ok, why

        judged = data / "other" / "mota_exploration" / "base" / "input"
        judged.mkdir(parents=True)
        ok, why = ale_mod.check_agents_last_exam_prerequisites()
        assert not ok and "JUDGE_API_KEY" in why


def test_ale_stop_containers_reaps_only_new_matching_sandboxes(monkeypatch):
    monkeypatch.setattr(
        ale_mod,
        "_list_ale_sandbox_containers",
        lambda: {
            "ale-dom-t1-old00001",
            "ale-dom-t1-new00002",
            "ale-other-task-99999999",
        },
    )
    rm_calls = []
    monkeypatch.setattr(
        ale_mod.subprocess,
        "run",
        lambda cmd, **_kw: rm_calls.append(cmd)
        or SimpleNamespace(returncode=0),
    )
    ale_mod._stop_ale_containers(
        "gbench-ale-abcd",
        None,
        before_sandboxes={"ale-dom-t1-old00001"},
        sandbox_prefixes=ale_mod._ale_sandbox_prefixes(["dom/t1"]),
    )
    assert rm_calls == [
        ["docker", "rm", "-f", "gbench-ale-abcd", "ale-dom-t1-new00002"]
    ]


def test_smoke_registry_covers_in_process_scorer_packages(monkeypatch):
    reg = smoke._registry()
    for name in (
        "t_eval",
        "causalbench",
        "ifeval",
        "agent_dojo",
        "bundled_detection",
        "i18n_translate",
    ):
        assert name in reg
    from gbench.runners.eval_suites import t_eval

    monkeypatch.setattr(
        t_eval, "missing_packages", lambda: ["sentence-transformers"]
    )
    ok, why = reg["t_eval"](None)
    assert ok is False and "sentence-transformers" in why
