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


# ---------------------------------------------------------------------------
# Live-validation follow-up regressions (R-P1-4..8, R-P2-2/6/9/11/12, R-P3-2/4)
# ---------------------------------------------------------------------------


def test_cli_bare_specdec_and_multimodal_only_do_not_leak_pillars(
    monkeypatch, tmp_path, capsys, caplog
):
    import logging

    parser = cli.create_parser()
    bare = parser.parse_args(
        ["--models", "org/m", "--specdec", "--remote-endpoint",
         "http://127.0.0.1:19999/v1"]
    )
    cfg = cli.get_config_from_args(bare)
    assert cfg.specdec_only is True

    fake_model = ModelConfig(
        name="org/m",
        short_name="m",
        hf_model_id="org/m",
        supports_multimodal=True,
    )
    monkeypatch.setattr(cli, "get_models_from_args", lambda _a: [fake_model])
    monkeypatch.setattr(
        cli, "get_formats_from_args", lambda _a: [ModelFormat.REMOTE]
    )

    for extra in (
        ["--specdec"],
        ["--specdec", "--multimodal-only"],
        ["--specdec-only", "--multimodal-only"],
        ["--golden-only", "--multimodal-only"],
        ["--evals-only", "--evals", "gsm8k", "--multimodal-only"],
        ["--quality-only", "--multimodal-only"],
    ):
        capsys.readouterr()
        with caplog.at_level(logging.INFO):
            rc = cli.main(
                [
                    "--models", "org/m",
                    "--remote-endpoint", "http://127.0.0.1:19999/v1",
                    "--tokenizer", "org/m",
                    "--results-dir", str(tmp_path / "r"),
                    "--dry-run",
                    *extra,
                ]
            )
        assert rc == 0, f"failed for {extra}"
        out = capsys.readouterr().out
        assert "serving_multimodal" not in out, f"leaked in {extra}: {out}"
        assert "throughput_multimodal" not in out, f"leaked in {extra}: {out}"
        assert "stress_test" not in out, f"leaked in {extra}: {out}"
        if extra == ["--specdec"]:
            assert any(
                "Algorithm: remote (server-configured)" in r.message
                for r in caplog.records
            )
        caplog.clear()


def test_cli_remote_specdec_only_fails_closed_on_exclusive_endpoint_busy(
    monkeypatch, tmp_path
):
    import json

    from gbench.utils import endpoint_lock

    fake_model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    monkeypatch.setattr(cli, "get_models_from_args", lambda _a: [fake_model])
    monkeypatch.setattr(
        cli, "get_formats_from_args", lambda _a: [ModelFormat.REMOTE]
    )
    monkeypatch.setattr(
        "gbench.utils.endpoint.list_served_models",
        lambda *_a, **_kw: [{"id": "org/m"}],
    )
    monkeypatch.setattr(
        "gbench.utils.verify_endpoint_functional",
        lambda *_a, **_kw: (True, "", 8192),
    )
    ep = "http://127.0.0.1:19998/v1"
    out_dir = tmp_path / "sd_busy"
    with endpoint_lock.hold(endpoint_lock.endpoint_key(ep), exclusive=True):
        rc = cli.main(
            [
                "--models", "org/m",
                "--remote-endpoint", ep,
                "--tokenizer", "org/m",
                "--specdec-only",
                "--results-dir", str(out_dir),
            ]
        )
    assert rc == cli.EXIT_HARNESS_ERROR
    summaries = list(out_dir.rglob("summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["failed_configurations"] == 1
    assert summary["successful_configurations"] == 0


def test_cli_early_gpu_busy_abort_stamps_gbench_in_metadata(
    monkeypatch, tmp_path
):
    import json

    fake_model = ModelConfig(
        name="org/m",
        short_name="m",
        hf_model_id="org/m",
        total_params_b=2.0,
    )
    monkeypatch.setattr(cli, "get_models_from_args", lambda _a: [fake_model])
    monkeypatch.setattr(cli, "tpu_host", lambda: None)
    monkeypatch.setattr(
        cli,
        "select_gpus",
        lambda *_a, **_kw: ([SimpleNamespace(uuid="GPU-0")], "ok"),
    )
    monkeypatch.setattr(
        cli, "weights_fit_advisory", lambda *_a, **_kw: (True, "fits")
    )
    monkeypatch.setattr(
        "gbench.utils.require_vllm_engine", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        cli, "check_gpu_ready", lambda *_a, **_kw: (False, "GPU busy")
    )
    monkeypatch.setattr(
        cli, "validate_gpu_config", lambda *_a, **_kw: (True, "ok")
    )
    out_dir = tmp_path / "gpu_busy"
    rc = cli.main(
        [
            "--models", "org/m",
            "--num-gpus", "1",
            "--specdec-only",
            "--results-dir", str(out_dir),
        ]
    )
    assert rc == cli.EXIT_HARNESS_ERROR
    metas = list(out_dir.rglob("metadata.json"))
    assert len(metas) == 1
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert "gbench" in meta and isinstance(meta["gbench"], dict)


def test_quality_key_relay_scenario_tag_and_concurrent_attribution(tmp_path):
    import http.client
    import json
    import os
    import shutil
    import socket
    import tempfile
    from datetime import datetime, timezone
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    assert quality_mod._split_model_subpath(
        "/s/dm-baseline/chat/completions"
    ) == (
        "/chat/completions",
        "dm-baseline",
    )
    assert quality_mod._split_model_subpath("/s/../chat/completions") == (
        "/s/../chat/completions",
        None,
    )
    assert quality_mod._split_model_subpath("/s/./models") == (
        "/s/./models",
        None,
    )

    seen_paths = []

    class _Up(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):  # noqa: N802
            seen_paths.append(("GET", self.path))
            body = b'{"data":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            seen_paths.append(("POST", self.path))
            body = b'{"id":"1","choices":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Up)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # Keep the AF_UNIX socket path short (<=107 bytes) even under a long
    # TMPDIR (e.g. $HOME/tmp or /var/tmp/...), as in test_quality_credentials.
    sock_dir = tempfile.mkdtemp(prefix="gbq_s_", dir="/tmp")
    sock_path = os.path.join(sock_dir, "r.sock")
    relay = None

    class _UnixConn(http.client.HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.connect(sock_path)

    def _req(method, path, body=b""):
        c = _UnixConn("localhost")
        hdrs = {quality_mod.RELAY_TOKEN_HEADER: relay.token}
        c.request(method, path, body=body or None, headers=hdrs)
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    try:
        relay = quality_mod.KeyRelay(
            ["k"],
            model_upstream=f"http://127.0.0.1:{srv.server_address[1]}/v1",
        ).start(sock_path)
        # dm-baseline only hits GET /models (startup probe, not inference).
        assert _req("GET", "/model/s/dm-baseline/models") == 200
        assert (
            _req(
                "POST",
                "/model/s/memory-recall/chat/completions",
                json.dumps({"model": "m", "messages": []}).encode(),
            )
            == 200
        )
        assert _req("POST", "/model/s/../chat/completions", b"{}") == 403
        rep = relay.report()
    finally:
        if relay is not None:
            relay.stop()
        srv.shutdown()
        shutil.rmtree(sock_dir, ignore_errors=True)

    assert seen_paths == [
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
    ]
    assert rep["model_calls_by_scenario"] == {
        "dm-baseline": 0,
        "memory-recall": 1,
    }

    # Overlapping concurrency=4 windows: sibling call MUST NOT mask
    # dm-baseline, even without a per-scenario qa-suite-summary.json span.
    meta = tmp_path / "repo"
    scen_dir = meta / "qa" / "scenarios"
    scen_dir.mkdir(parents=True)
    (scen_dir / "dm.md").write_text(
        "```yaml qa-scenario\nid: dm-baseline\n"
        "title: DM baseline conversation\n```\n",
        encoding="utf-8",
    )
    (scen_dir / "mem.md").write_text(
        "```yaml qa-scenario\nid: memory-recall\n"
        "title: Memory recall\n```\n",
        encoding="utf-8",
    )
    cfg = BenchmarkConfig(results_dir=str(tmp_path / "out"))
    cfg.initialize()
    runner = quality_mod.QualityBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    t_same = datetime(2026, 12, 19, 0, 0, 5, tzinfo=timezone.utc).timestamp()
    qa = {
        "run": {"concurrency": 4},
        "counts": {"total": 2, "passed": 1, "failed": 1},
        "scenarios": [
            {"name": "DM baseline conversation", "status": "fail"},
            {"name": "Memory recall", "status": "pass"},
        ],
    }
    res = runner._score(
        model,
        ModelFormat.REMOTE,
        "deadbeef",
        qa,
        {},
        {**rep, "model_call_times": [t_same]},
        meta,
        False,
        False,
        [],
        {},
        tmp_path / "out" / "q.json",
    )
    assert res["total_scenarios"] == 1
    assert res["passed_scenarios"] == 1
    assert res["harness_error_scenarios"][0]["id"] == "dm-baseline"
    assert res["harness_error_scenarios"][0]["harness_errors"] == {
        "no_model_endpoint_calls": 1
    }


def test_swe_lancer_lock_uses_gbench_cache_dir_and_reaps_alcatraz_siblings(
    monkeypatch, tmp_path
):
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(sl_mod, "gbench_cache_dir", lambda: str(cache_dir))
    with sl_mod._alcatraz_host_lock():
        assert (cache_dir / sl_mod._ALCATRAZ_LOCK_NAME).exists()

    uid = "da142180-1111-2222-3333-444444444444"
    old_uid = "00000000-0000-0000-0000-000000000000"
    calls = []

    def _fake_run(argv, **_kw):
        calls.append(list(argv))
        if argv[:3] == ["docker", "network", "ls"]:
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "bridge\n"
                    f"tinydockernet-alcatraz-{old_uid}\n"
                    f"tinydockernet-alcatraz-{uid}\n"
                    "unrelated_net\n"
                ),
            )
        if argv[:3] == ["docker", "ps", "-a"] and "--filter" in argv:
            return SimpleNamespace(
                returncode=0,
                stdout=f"container0-{uid}\n",
            )
        if argv[:3] == ["docker", "ps", "-a"]:
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    f"container0-{old_uid}\n"
                    f"container0-{uid}\n"
                    f"alpinesocat-jupyter-alcatraz-{uid}\n"
                    "unrelated-container\n"
                ),
            )
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(sl_mod.subprocess, "run", _fake_run)
    sl_mod._stop_container(
        "gbench-swelancer-ic_swe-abc",
        None,
        before_containers={f"container0-{old_uid}"},
        before_networks={"bridge", f"tinydockernet-alcatraz-{old_uid}"},
    )
    assert [
        "docker", "rm", "-f",
        f"alpinesocat-jupyter-alcatraz-{uid}",
        f"container0-{uid}",
    ] in calls
    assert [
        "docker", "network", "rm", f"tinydockernet-alcatraz-{uid}"
    ] in calls
    assert not any(
        "unrelated" in tok or old_uid in tok
        for c in calls
        if c[:2] in (["docker", "rm"], ["docker", "network"]) and "rm" in c
        for tok in c
    )


def test_terminal_bench_stop_container_reaps_only_own_trials(
    monkeypatch, tmp_path
):
    from gbench.runners.eval_suites import terminal_bench as tb_mod

    job = tmp_path / "2026-12-20__00-00-00"
    (job / "mcmc-sampling-stan__mjbbm3a").mkdir(parents=True)
    calls = []

    def _fake_run(argv, **_kw):
        calls.append(list(argv))
        if argv[:3] == ["docker", "ps", "-a"]:
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "mcmc-sampling-stan__mjbbm3a__env-main-1\t"
                    "com.docker.compose.project="
                    "mcmc-sampling-stan__mjbbm3a__env\n"
                    "other-task__zzzzzzz__env-main-1\t"
                    "com.docker.compose.project=other-task__zzzzzzz__env\n"
                    "mcmc-sampling-stan__mjbbm3a__verifier__v1-main-1\t"
                    "com.docker.compose.project="
                    "mcmc-sampling-stan__mjbbm3a__verifier__v1\n"
                ),
            )
        if argv[:3] == ["docker", "network", "ls"]:
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "mcmc-sampling-stan__mjbbm3a__env_default\t"
                    "com.docker.compose.project="
                    "mcmc-sampling-stan__mjbbm3a__env\n"
                    "other-task__zzzzzzz__env_default\t"
                    "com.docker.compose.project=other-task__zzzzzzz__env\n"
                ),
            )
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(tb_mod.subprocess, "run", _fake_run)
    tb_mod._stop_container(
        "gbench-terminal-bench-1",
        None,
        jobs_dir=str(tmp_path),
        before_containers=set(),
        before_networks=set(),
    )
    assert [
        "docker", "rm", "-f",
        "mcmc-sampling-stan__mjbbm3a__env-main-1",
        "mcmc-sampling-stan__mjbbm3a__verifier__v1-main-1",
    ] in calls
    assert [
        "docker", "network", "rm",
        "mcmc-sampling-stan__mjbbm3a__env_default",
    ] in calls
    assert not any(
        "other-task" in tok
        for c in calls
        if "rm" in c
        for tok in c
    )


def test_serving_thinking_uses_chat_and_forwards_reasoning_parser(monkeypatch):
    from gbench.core.config import serve_args_for

    cfg_off = BenchmarkConfig(reasoning_parser="gemma4", eval_thinking=False)
    assert serve_args_for(cfg_off, "perf") == []
    cfg_on = BenchmarkConfig(
        reasoning_parser="gemma4", eval_thinking=True, thinking=True
    )
    assert serve_args_for(cfg_on, "perf") == ["--reasoning-parser", "gemma4"]
    cfg_none = BenchmarkConfig(
        reasoning_parser="none", eval_thinking=True, thinking=True
    )
    assert serve_args_for(cfg_none, "perf") == []

    captured = {}

    async def _fake_bench(**kw):
        captured.update(kw)
        return {"completed": 1}

    fake_serve = types.ModuleType("vllm.benchmarks.serve")
    fake_serve.benchmark = _fake_bench
    fake_serve.TaskType = SimpleNamespace(GENERATION="gen")
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(
        sys.modules, "vllm.benchmarks", types.ModuleType("vllm.benchmarks")
    )
    monkeypatch.setitem(sys.modules, "vllm.benchmarks.serve", fake_serve)
    monkeypatch.setattr("gbench.utils.check_vllm_available", lambda: True)

    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    runner = serving_mod.ServingBenchmarkRunner(cfg_on)
    runner.server_port = 18001
    asyncio.run(
        runner._run_benchmark_async(model, ModelFormat.HF, 1, 1, [], None)
    )
    assert captured["endpoint_type"] == "openai-chat"
    assert captured["api_url"] == "http://127.0.0.1:18001/v1/chat/completions"
    assert captured["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": True}
    }

    captured.clear()
    runner_off = serving_mod.ServingBenchmarkRunner(cfg_off)
    runner_off.server_port = 18001
    asyncio.run(
        runner_off._run_benchmark_async(model, ModelFormat.HF, 1, 1, [], None)
    )
    assert captured["endpoint_type"] == "openai"
    assert captured["api_url"] == "http://127.0.0.1:18001/v1/completions"


def test_serving_validates_dataset_before_starting_server(
    monkeypatch, tmp_path
):
    bad_json = tmp_path / "data.json"
    bad_json.write_text("[]", encoding="utf-8")
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")

    def _no_start(*_a, **_kw):
        raise AssertionError("_start_server must not be called")

    for ds, path in (
        ("custom", None),
        ("custom", str(bad_json)),
        ("custom", str(tmp_path / "missing.jsonl")),
        ("hf", None),
    ):
        cfg = BenchmarkConfig(
            dataset=ds, dataset_path=path, results_dir=str(tmp_path)
        )
        runner = serving_mod.ServingBenchmarkRunner(cfg)
        monkeypatch.setattr(runner, "_start_server", _no_start)
        with pytest.raises(serving_mod.ServingConfigError):
            runner.run_all(model, ModelFormat.HF, multimodal=False)

    class _BaseHF:
        SUPPORTED_DATASET_PATHS: set[str] = set()

    class _SubHF(_BaseHF):
        SUPPORTED_DATASET_PATHS = {"openai/gsm8k"}

    fake_ds = types.ModuleType("vllm.benchmarks.datasets")
    fake_ds.HuggingFaceDataset = _BaseHF
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(
        sys.modules, "vllm.benchmarks", types.ModuleType("vllm.benchmarks")
    )
    monkeypatch.setitem(sys.modules, "vllm.benchmarks.datasets", fake_ds)
    cfg_hf = BenchmarkConfig(
        dataset="hf",
        dataset_path="org/not-supported",
        results_dir=str(tmp_path),
    )
    runner_hf = serving_mod.ServingBenchmarkRunner(cfg_hf)
    monkeypatch.setattr(runner_hf, "_start_server", _no_start)
    with pytest.raises(serving_mod.ServingConfigError, match="Unsupported"):
        runner_hf.run_all(model, ModelFormat.HF, multimodal=False)


def test_serving_records_actual_input_length_without_fake_template_delta(
    tmp_path,
):
    assert (
        serving_mod.ServingBenchmarkRunner._measured_input_length(
            {},
            [SimpleNamespace(prompt_len=40), SimpleNamespace(prompt_len=60)],
        )
        == 50
    )
    assert (
        serving_mod.ServingBenchmarkRunner._measured_input_length(
            {"total_input_tokens": 300, "completed": 3}, []
        )
        == 100
    )
    cfg = BenchmarkConfig(
        dataset="hf",
        input_lengths=[128],
        output_lengths=[32],
        num_iterations=1,
        results_dir=str(tmp_path),
    )
    cfg.initialize()
    runner = serving_mod.ServingBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    agg = runner._aggregate_serving_results(
        [
            {
                "completed": 2,
                "ttfts": [0.1, 0.2],
                "itls": [[0.01], [0.02]],
                "output_lens": [32, 32],
                "input_length_actual": 55,
                "request_throughput": 2.0,
                "output_throughput": 64.0,
                "total_token_throughput": 174.0,
            }
        ],
        model,
        ModelFormat.HF,
        batch_size=1,
        multimodal=False,
    )
    assert agg["dataset"] == "hf"
    assert agg["input_length_actual"] == 55
    assert "input_length_template_tokens" not in agg


def test_stress_certify_expands_and_bisects_when_hi_passes(monkeypatch):
    cfg = BenchmarkConfig(stress_certify="always")
    runner = stress_mod.StressTestRunner(cfg)
    runner.max_qps = 100.0
    runner._probe_e2e_ms = 100.0
    runner._last_pass_p90_s = 0.1

    def _fake_verdict(rate, _m, _f, min_n=None, cache=None):
        if cache is not None:
            cache[rate] = {"request_rate_qps": rate}
        return "pass" if rate <= 6.0 else "fail"

    monkeypatch.setattr(runner, "_point_verdict", _fake_verdict)
    monkeypatch.setattr(runner, "_probe_cost_min", lambda *_a: 0.1)
    monkeypatch.setattr(runner, "_min_down_qps", lambda: 0.1)
    monkeypatch.setattr(runner, "_certify_n", lambda: 1099)

    out = runner._certify_knee(
        None, None, {"pass": 2.0, "fail": 4.0}, consistent=False
    )
    assert out["certified"] is True
    assert out["upper_bracket_passed"] is True
    assert out["upper_bound_certified"] is True
    lo, hi = out["interval"]
    assert lo <= 6.0 < hi
    assert hi / lo <= runner.CERTIFY_STOP_RATIO + 1e-6

    # When budget runs out before certifying the expanded upper bound, the
    # note must mention the uncertified upper bound even when ratio is wide.
    cfg_auto = BenchmarkConfig(
        stress_certify="auto", stress_certify_budget=1.0
    )
    r_auto = stress_mod.StressTestRunner(cfg_auto)
    r_auto.max_qps = 100.0
    r_auto._probe_e2e_ms = 100.0
    r_auto._last_pass_p90_s = 0.1
    monkeypatch.setattr(r_auto, "_point_verdict", _fake_verdict)
    monkeypatch.setattr(
        r_auto, "_probe_cost_min", lambda rate, *_a: 5.0 if rate > 4.0 else 0.1
    )
    monkeypatch.setattr(r_auto, "_min_down_qps", lambda: 0.1)
    monkeypatch.setattr(r_auto, "_certify_n", lambda: 1099)
    out_b = r_auto._certify_knee(
        None, None, {"pass": 2.0, "fail": 4.0}, consistent=False
    )
    assert out_b["upper_bound_certified"] is False
    assert "was not certified at n=1099" in out_b["note"]
