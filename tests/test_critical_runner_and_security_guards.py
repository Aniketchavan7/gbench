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

"""Regression tests for runner integrity, plugin loading, and ALE telemetry."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gbench import cli
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.runners import serving as serving_mod
from gbench.runners import specdec as specdec_mod
from gbench.runners import throughput as tp_mod
from gbench.runners.eval_suites import agents_last_exam as ale_mod
from gbench.runners.eval_suites import swe_bench_live as sbl_mod

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# SpecDec: port ownership, metrics_available, and fail-closed num_drafts
# ---------------------------------------------------------------------------


def test_specdec_rejects_foreign_listener_on_health_port(
    monkeypatch, tmp_path
):
    stopped = []

    class _FakeProc:
        pid = 42424

        def poll(self):
            return None

    monkeypatch.delenv("GBENCH_VLLM_BIN", raising=False)
    monkeypatch.setattr(
        specdec_mod, "resolve_server_port", lambda: (18123, "auto")
    )
    monkeypatch.setattr(specdec_mod, "vllm_cli", lambda: ["vllm"])
    monkeypatch.setattr(
        specdec_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc()
    )
    monkeypatch.setattr(
        specdec_mod._process_groups, "track", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        specdec_mod.requests,
        "get",
        lambda *_a, **_kw: SimpleNamespace(status_code=200),
    )
    monkeypatch.setattr(
        serving_mod, "listener_owned_by_session", lambda port, pid: False
    )

    cfg = BenchmarkConfig(results_dir=str(tmp_path), specdec_tp_size=1)
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    monkeypatch.setattr(
        runner,
        "_stop_managed_server",
        lambda proc, **_kw: stopped.append(proc),
    )
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")

    with pytest.raises(RuntimeError, match="Another process answers on port"):
        runner._start_managed_vllm_server(
            model, {"method": "mtp", "num_speculative_tokens": 3}
        )
    assert stopped, "managed child process must be stopped on port collision"


def test_specdec_skips_ownership_check_when_vllm_bin_set(
    monkeypatch, tmp_path, caplog
):
    class _FakeProc:
        pid = 42425

        def poll(self):
            return None

    monkeypatch.setenv("GBENCH_VLLM_BIN", "/custom/vllm-wrapper")
    monkeypatch.setattr(
        specdec_mod, "resolve_server_port", lambda: (18124, "auto")
    )
    monkeypatch.setattr(
        specdec_mod, "vllm_cli", lambda: ["/custom/vllm-wrapper"]
    )
    monkeypatch.setattr(
        specdec_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc()
    )
    monkeypatch.setattr(
        specdec_mod._process_groups, "track", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        specdec_mod.requests,
        "get",
        lambda *_a, **_kw: SimpleNamespace(status_code=200),
    )

    def _must_not_call(*_a, **_kw):
        raise AssertionError("listener_owned_by_session must be skipped")

    monkeypatch.setattr(
        serving_mod, "listener_owned_by_session", _must_not_call
    )
    cfg = BenchmarkConfig(results_dir=str(tmp_path), specdec_tp_size=1)
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    with caplog.at_level(logging.WARNING, logger=specdec_mod.logger.name):
        proc, url, port = runner._start_managed_vllm_server(model, None)
    runner._close_log_fh(proc)
    assert port == 18124 and url == "http://127.0.0.1:18124/v1"
    warnings = [
        r.message for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert any(
        "GBENCH_VLLM_BIN is set" in msg
        and "different speculative server" in msg
        for msg in warnings
    )


def test_specdec_warns_when_proc_ownership_unreadable(
    monkeypatch, tmp_path, caplog
):
    class _FakeProc:
        pid = 42426

        def poll(self):
            return None

    monkeypatch.delenv("GBENCH_VLLM_BIN", raising=False)
    monkeypatch.setattr(
        specdec_mod, "resolve_server_port", lambda: (18127, "auto")
    )
    monkeypatch.setattr(specdec_mod, "vllm_cli", lambda: ["vllm"])
    monkeypatch.setattr(
        specdec_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc()
    )
    monkeypatch.setattr(
        specdec_mod._process_groups, "track", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        specdec_mod.requests,
        "get",
        lambda *_a, **_kw: SimpleNamespace(status_code=200),
    )
    monkeypatch.setattr(
        serving_mod, "listener_owned_by_session", lambda _port, _pid: None
    )
    cfg = BenchmarkConfig(results_dir=str(tmp_path), specdec_tp_size=1)
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    with caplog.at_level(logging.WARNING, logger=specdec_mod.logger.name):
        proc, _url, _port = runner._start_managed_vllm_server(model, None)
    runner._close_log_fh(proc)
    warnings = [
        r.message for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert any(
        "/proc" in msg and "different speculative server" in msg
        for msg in warnings
    )


def test_specdec_metrics_available_requires_spec_drafts_counter():
    assert specdec_mod._has_specdec_counters(None, {"spec_drafts": 1}) is False
    assert specdec_mod._has_specdec_counters({"spec_drafts": 0}, None) is False
    assert (
        specdec_mod._has_specdec_counters({"prompt_tokens": 10}, {}) is False
    )
    assert (
        specdec_mod._has_specdec_counters(
            {"prompt_tokens": 10}, {"spec_drafts": 5}
        )
        is False
    )
    assert (
        specdec_mod._has_specdec_counters(
            {"spec_drafts": 0.0}, {"spec_drafts": 5.0}
        )
        is True
    )


@pytest.mark.parametrize("bad_drafts", [None, 0, 0.0, -3, False])
def test_specdec_managed_speculative_run_fails_closed_without_drafts(
    monkeypatch, tmp_path, bad_drafts
):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="org/m-assistant",
        specdec_draft_length=3,
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        specdec_no_baseline=True,
        results_dir=str(tmp_path),
    )
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    stopped = []
    monkeypatch.setattr(
        runner,
        "_start_managed_vllm_server",
        lambda _m, _s: (MagicMock(), "http://127.0.0.1:18125/v1", 18125),
    )
    monkeypatch.setattr(
        runner, "_stop_managed_server", lambda p: stopped.append(p)
    )
    monkeypatch.setattr(
        specdec_mod._endpoint,
        "resolve_served_model",
        lambda *_a, **_kw: "org/m",
    )

    async def _fake_exec(**_kw):
        return {
            "overall": {"output_tok_s": 145.0, "num_drafts": bad_drafts},
            "per_category": {},
            "num_conversations": 2,
            "metrics_available": False,
        }

    monkeypatch.setattr(runner, "_execute_workload", _fake_exec)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    with pytest.raises(RuntimeError, match="num_drafts="):
        runner.run(model)
    assert len(stopped) == 1


def test_specdec_managed_baseline_allows_missing_num_drafts(
    monkeypatch, tmp_path
):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_dataset="random",
        specdec_limit=1,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    monkeypatch.setattr(
        runner,
        "_start_managed_vllm_server",
        lambda _m, _s: (MagicMock(), "http://127.0.0.1:18126/v1", 18126),
    )
    monkeypatch.setattr(runner, "_stop_managed_server", lambda _p: None)
    monkeypatch.setattr(
        specdec_mod._endpoint,
        "resolve_served_model",
        lambda *_a, **_kw: "org/m",
    )

    async def _fake_exec(**_kw):
        return {
            "overall": {"output_tok_s": 100.0, "num_drafts": None},
            "per_category": {},
            "num_conversations": 1,
            "metrics_available": False,
        }

    monkeypatch.setattr(runner, "_execute_workload", _fake_exec)
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    res = runner.run(model)
    assert res["overall"]["output_tok_s"] == 100.0


# ---------------------------------------------------------------------------
# Multimodal offline throughput: --dataset-path, log persistence, validation
# ---------------------------------------------------------------------------


def _run_fake_mm_throughput(
    monkeypatch,
    tmp_path,
    *,
    stdout: str,
    stderr: str = "",
    total_num_tokens: int = 2354,
    per_img=(258, "processor"),
    iteration: int | None = 1,
):
    cfg = BenchmarkConfig(results_dir=str(tmp_path), enable_logging=True)
    cfg.initialize()
    runner = tp_mod.ThroughputBenchmarkRunner(cfg)
    monkeypatch.setattr(runner, "_mm_image_tokens", lambda _m, _f: per_img)
    monkeypatch.setattr(runner, "_operator_engine_args", lambda: ([], []))
    monkeypatch.setattr(tp_mod, "vllm_cli", lambda: ["vllm"])
    seen = {}

    def _fake_sub(cmd, timeout=None):
        seen["cmd"] = list(cmd)
        out_json = Path(cmd[cmd.index("--output-json") + 1])
        out_json.write_text(
            json.dumps(
                {
                    "elapsed_time": 0.8,
                    "num_requests": 2,
                    "total_num_tokens": total_num_tokens,
                    "requests_per_second": 2.5,
                    "tokens_per_second": total_num_tokens / 0.8,
                }
            ),
            encoding="utf-8",
        )
        return 0, stdout, stderr

    monkeypatch.setattr(runner, "_run_offline_subprocess", _fake_sub)
    model = ModelConfig(
        name="org/vlm", short_name="vlm", hf_model_id="org/vlm"
    )
    res = runner._run_multimodal_throughput(
        model,
        ModelFormat.HF,
        num_prompts=2,
        output_length=8,
        input_length=128,
        iteration=iteration,
    )
    return res, seen["cmd"], cfg


def test_mm_throughput_passes_dataset_path_and_saves_log(
    monkeypatch, tmp_path
):
    res, cmd, cfg = _run_fake_mm_throughput(
        monkeypatch,
        tmp_path,
        stdout="Throughput: 2.47 requests/s\n",
        stderr="engine info\n",
        total_num_tokens=2354,
        iteration=2,
    )
    assert cmd[cmd.index("--dataset-name") + 1] == "random-mm"
    assert cmd[cmd.index("--dataset-path") + 1] == "unused"
    assert res["total_output_tokens"] == 16
    assert res["input_length"] == 128 + 4 * 258
    logs = list((cfg.log_manager.results_dir / "logs").glob("*inmm128*iter2*"))
    assert len(logs) == 1
    body = logs[0].read_text(encoding="utf-8")
    assert "Throughput: 2.47 requests/s" in body
    assert "engine info" in body


def test_mm_throughput_rejects_random_dataset_fallback(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="default to random dataset"):
        _run_fake_mm_throughput(
            monkeypatch,
            tmp_path,
            stdout=(
                "When dataset path is not set, it will default to random "
                "dataset\nThroughput: 4.02 requests/s\n"
            ),
            total_num_tokens=2354,
        )
    logs = list(tmp_path.rglob("*inmm128*.log"))
    assert len(logs) == 1


def test_mm_throughput_rejects_dropped_image_prompt_tokens(
    monkeypatch, tmp_path
):
    # 2 prompts x (137 prompt + 8 output) = 290, matching 0-image fallback.
    with pytest.raises(RuntimeError, match="Images appear to have been"):
        _run_fake_mm_throughput(
            monkeypatch,
            tmp_path,
            stdout="Throughput: 4.02 requests/s\n",
            total_num_tokens=290,
        )


def test_mm_throughput_allows_dynamic_res_config_count(monkeypatch, tmp_path):
    # Static config says 256, dynamic-res 256x256 image emits 64 tokens/img.
    res, _cmd, _cfg = _run_fake_mm_throughput(
        monkeypatch,
        tmp_path,
        stdout="ok\n",
        total_num_tokens=2 * (137 + 4 * 64 + 8),
        per_img=(256, "config"),
    )
    assert res["per_image_tokens_source"] == "config"


@pytest.mark.parametrize("kept_images", [2, 3])
def test_mm_throughput_rejects_partial_image_drop_for_processor(
    monkeypatch, tmp_path, kept_images
):
    # 4 images expected at 258 tok/img; dropping 1 or 2 must fail (80% floor).
    with pytest.raises(RuntimeError, match="Images appear to have been"):
        _run_fake_mm_throughput(
            monkeypatch,
            tmp_path,
            stdout="ok\n",
            total_num_tokens=2 * (128 + kept_images * 258 + 8),
            per_img=(258, "processor"),
        )


@pytest.mark.parametrize(
    "bad_metrics",
    [
        {},
        {"total_num_tokens": None},
        {"total_num_tokens": True},
        {"total_num_tokens": "2354"},
        {"total_num_tokens": float("nan")},
        {"total_num_tokens": float("inf")},
        {"total_prompt_tokens": False},
        {"total_prompt_tokens": float("nan")},
    ],
)
def test_mm_throughput_validator_fails_closed_without_finite_tokens(
    bad_metrics,
):
    with pytest.raises(RuntimeError, match="could not be verified"):
        tp_mod._validate_mm_throughput_output(
            stdout="",
            stderr="",
            metrics=bad_metrics,
            num_prompts=2,
            text_len=128,
            out_toks=16,
            n_img=4,
            per_img=258,
            per_img_source="processor",
        )


def test_mm_throughput_validator_uses_prompt_tokens_fallback():
    tp_mod._validate_mm_throughput_output(
        stdout="",
        stderr="",
        metrics={"total_prompt_tokens": 2320, "total_output_tokens": 16},
        num_prompts=2,
        text_len=128,
        out_toks=16,
        n_img=4,
        per_img=258,
        per_img_source="processor",
    )
    with pytest.raises(RuntimeError, match="Images appear to have been"):
        tp_mod._validate_mm_throughput_output(
            stdout="",
            stderr="",
            metrics={"total_prompt_tokens": 274, "total_output_tokens": 16},
            num_prompts=2,
            text_len=128,
            out_toks=16,
            n_img=4,
            per_img=258,
            per_img_source="processor",
        )


def test_parse_throughput_output_populates_total_num_tokens(tmp_path):
    cfg = BenchmarkConfig(results_dir=str(tmp_path))
    runner = tp_mod.ThroughputBenchmarkRunner(cfg)
    parsed = runner._parse_throughput_output(
        "Throughput: 2.5 requests/s, 1000.0 total tokens/s, "
        "20.0 output tokens/s\n"
        "Total num prompt tokens: 2320\n"
        "Total num output tokens: 16\n"
    )
    assert parsed["total_prompt_tokens"] == 2320
    assert parsed["total_output_tokens"] == 16
    assert parsed["total_num_tokens"] == 2336


# ---------------------------------------------------------------------------
# swe_bench_live: artifact stripping and apply_patch failure detection
# ---------------------------------------------------------------------------


def test_strip_artifact_diff_sections_drops_cache_and_ctrf_only():
    cache_diff = (
        "diff --git a/.cache/clangd/idx.json b/.cache/clangd/idx.json\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/.cache/clangd/idx.json\n"
        "@@ -0,0 +1 @@\n+{}\n"
    )
    ctrf_diff = (
        "diff --git a/reports/run.ctrf.json b/reports/run.ctrf.json\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/reports/run.ctrf.json\n"
        "@@ -0,0 +1 @@\n+{}\n"
    )
    src_diff = (
        "diff --git a/src/foo.cpp b/src/foo.cpp\n"
        "--- a/src/foo.cpp\n"
        "+++ b/src/foo.cpp\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    cleaned_only, stripped_only = sbl_mod.strip_artifact_diff_sections(
        cache_diff + ctrf_diff
    )
    assert cleaned_only == ""
    assert stripped_only == [
        ".cache/clangd/idx.json",
        "reports/run.ctrf.json",
    ]

    cleaned_mix, stripped_mix = sbl_mod.strip_artifact_diff_sections(
        cache_diff + src_diff + ctrf_diff
    )
    assert cleaned_mix == src_diff
    assert stripped_mix == [
        ".cache/clangd/idx.json",
        "reports/run.ctrf.json",
    ]

    # Renaming a real file into .cache/ is preserved (not purely an artifact).
    rename_diff = (
        "diff --git a/src/foo.cpp b/.cache/foo.cpp\n"
        "rename from src/foo.cpp\n"
        "rename to .cache/foo.cpp\n"
    )
    assert sbl_mod.strip_artifact_diff_sections(rename_diff) == (
        rename_diff,
        [],
    )


def test_swe_bench_live_patch_apply_guard_script_records_verbose_only(
    tmp_path,
):
    pkg = tmp_path / "launch" / "core"
    pkg.mkdir(parents=True)
    (tmp_path / "launch" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "runtime.py").write_text(
        "class _RT:\n"
        "    def __init__(self, iid):\n"
        "        self.iid = iid\n"
        "    def apply_patch(self, patch, verbose=False):\n"
        "        return self.iid != 'org__repo-bad'\n"
        "class SetupRuntime:\n"
        "    @staticmethod\n"
        "    def from_launch_image(image, instance_id, platform='linux',\n"
        "                          command_timeout=30):\n"
        "        return _RT(instance_id)\n",
        encoding="utf-8",
    )
    ev = tmp_path / "evaluation"
    ev.mkdir()
    (ev / "__init__.py").write_text("", encoding="utf-8")
    (ev / "evaluation.py").write_text(
        "from launch.core.runtime import SetupRuntime\n"
        "for iid in ('org__repo-ok', 'org__repo-bad'):\n"
        "    rt = SetupRuntime.from_launch_image('img', iid, 'linux')\n"
        "    rt.apply_patch('test-patch')\n"
        "    rt.apply_patch('sol-patch', verbose=True)\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval"
    guard = sbl_mod._write_patch_apply_guard(str(tmp_path))
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, guard, "--output_dir", str(out_dir)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    ok_rec = json.loads(
        (out_dir / "org__repo-ok" / "patch_apply.json").read_text()
    )
    bad_rec = json.loads(
        (out_dir / "org__repo-bad" / "patch_apply.json").read_text()
    )
    assert ok_rec == {"instance_id": "org__repo-ok", "applied": True}
    assert bad_rec == {"instance_id": "org__repo-bad", "applied": False}


def test_swe_bench_live_launch_scorer_demotes_failed_apply_and_artifacts(
    monkeypatch,
):
    monkeypatch.setattr(
        sbl_mod,
        "host_pull_images",
        lambda images, workers=1: {i: {"state": "present"} for i in images},
    )
    rows = [
        {"instance_id": "org__r-ok", "_split": "cpp", "docker_image": "i:1"},
        {"instance_id": "org__r-bad", "_split": "cpp", "docker_image": "i:2"},
        {"instance_id": "org__r-art", "_split": "cpp", "docker_image": "i:3"},
    ]
    seen_preds = {}

    def _fake_run(cmd, **_kw):
        out = Path(cmd[cmd.index("--output_dir") + 1])
        preds = json.loads(Path(cmd[cmd.index("--patch_dir") + 1]).read_text())
        seen_preds.update(preds)
        for iid, applied in (("org__r-ok", True), ("org__r-bad", False)):
            d = out / iid
            d.mkdir(parents=True, exist_ok=True)
            (d / "patch_apply.json").write_text(
                json.dumps({"instance_id": iid, "applied": applied})
            )
        # Simulate upstream marking org__r-bad resolved despite apply failure.
        (out / "results.json").write_text(
            json.dumps(
                {
                    "submitted": 3,
                    "success": 2,
                    "failure": 0,
                    "empty_patch": 1,
                    "error": 0,
                    "incomplete": 0,
                    "success_ids": ["org__r-ok", "org__r-bad"],
                    "failure_ids": [],
                    "empty_patch_ids": ["org__r-art"],
                    "error_ids": [],
                    "incomplete_ids": [],
                }
            )
        )
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(sbl_mod.subprocess, "run", _fake_run)
    traces = [
        {
            "extra_payload": {"instance_id": "org__r-ok"},
            "agent_patch": "diff --git a/a.cpp b/a.cpp\n+1\n",
        },
        {
            "extra_payload": {"instance_id": "org__r-bad"},
            "agent_patch": "diff --git a/b.cpp b/b.cpp\n+1\n",
        },
        {
            "extra_payload": {"instance_id": "org__r-art"},
            "agent_patch": (
                "diff --git a/.cache/clangd/x.json b/.cache/clangd/x.json\n"
                "+{}\n"
            ),
        },
    ]
    metrics = {}
    asyncio.run(
        sbl_mod.make_launch_scorer("ccpp", rows, "linux", 2, metrics)(traces)
    )
    assert seen_preds["org__r-art"]["model_patch"] == ""
    assert metrics["stripped_artifact_paths"] == {
        "org__r-art": [".cache/clangd/x.json"]
    }
    assert [t["is_correct"] for t in traces] == [True, False, False]
    assert traces[1].get("patch_apply_failed") is True
    rep = metrics["harness_report"]
    assert rep["success_ids"] == ["org__r-ok"] and rep["success"] == 1
    assert rep["failure_ids"] == ["org__r-bad"] and rep["failure"] == 1
    assert rep["patch_apply_failed_ids"] == ["org__r-bad"]


def test_swe_bench_live_fallback_detects_stdout_apply_failure(tmp_path):
    preds = {
        "a": {"model_patch": "diff --git a/src/a.cs b/src/a.cs\n+1\n"},
        "b": {"model_patch": "diff --git a/src/b.cs b/src/b.cs\n+1\n"},
    }
    out_matched = (
        "<<<<<<PATCH FAILED TO APPLY CLEANLY\n"
        "error: src/b.cs: already exists in working directory\n>>>>>>\n"
    )
    assert sbl_mod._detect_patch_apply_failures(
        str(tmp_path), preds, out_matched
    ) == (["b"], False)

    out_ambig = "<<<<<<PATCH FAILED TO APPLY CLEANLY\nerror: corrupt\n>>>>>>\n"
    assert sbl_mod._detect_patch_apply_failures(
        str(tmp_path), preds, out_ambig
    ) == (["a", "b"], True)


def test_swe_bench_live_guard_strips_preexisting_untracked_only(tmp_path):
    pkg = tmp_path / "launch" / "core"
    pkg.mkdir(parents=True)
    (tmp_path / "launch" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "runtime.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "LOG = Path(__file__).resolve().parents[2] / 'calls.jsonl'\n"
        "class _Container:\n"
        "    def __init__(self, state):\n"
        "        self.state = state\n"
        "    def exec_run(self, cmd, workdir=None, demux=False):\n"
        "        parts = [p.encode() for p in self.state]\n"
        "        raw = b'\\x00'.join(parts) + b'\\x00'\n"
        "        return (0, (raw, b'')) if demux else (0, raw)\n"
        "class _RT:\n"
        "    working_dir = '/testbed'\n"
        "    def __init__(self, iid):\n"
        "        self.iid = iid\n"
        "        self.untracked = [\n"
        "            'go1.24.5.linux-amd64.tar.gz',\n"
        "            'reports/go-test-results.json',\n"
        "            'examples/datasets/busy',\n"
        "        ]\n"
        "        self.container = _Container(self.untracked)\n"
        "    def apply_patch(self, patch, verbose=False):\n"
        "        if not verbose:\n"
        "            # Simulate test_patch adding a brand-new test file.\n"
        "            self.untracked.append(\n"
        "                'pkg/new_from_test_patch_test.go'\n"
        "            )\n"
        "            return True\n"
        "        with LOG.open('a', encoding='utf-8') as fh:\n"
        "            rec = {'iid': self.iid, 'patch': patch}\n"
        "            fh.write(json.dumps(rec) + '\\n')\n"
        "        return self.iid != 'org__hunk-fail'\n"
        "class SetupRuntime:\n"
        "    @staticmethod\n"
        "    def from_launch_image(image, instance_id, platform='linux',\n"
        "                          command_timeout=30):\n"
        "        return _RT(instance_id)\n",
        encoding="utf-8",
    )
    tar_sec = (
        "diff --git a/go1.24.5.linux-amd64.tar.gz "
        "b/go1.24.5.linux-amd64.tar.gz\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "Binary files /dev/null and b/go1.24.5.linux-amd64.tar.gz differ\n"
    )
    rep_sec = (
        "diff --git a/reports/go-test-results.json "
        "b/reports/go-test-results.json\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/reports/go-test-results.json\n"
        "@@ -0,0 +1 @@\n+{}\n"
    )
    busy_sec = (
        "diff --git a/examples/datasets/busy b/examples/datasets/busy\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
    )
    src_sec = (
        "diff --git a/pkg/postgres.go b/pkg/postgres.go\n"
        "--- a/pkg/postgres.go\n"
        "+++ b/pkg/postgres.go\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    test_collision_sec = (
        "diff --git a/pkg/new_from_test_patch_test.go "
        "b/pkg/new_from_test_patch_test.go\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/pkg/new_from_test_patch_test.go\n"
        "@@ -0,0 +1 @@\n+package pkg\n"
    )
    mod_sec = (
        "diff --git a/reports/go-test-results.json "
        "b/reports/go-test-results.json\n"
        "--- a/reports/go-test-results.json\n"
        "+++ b/reports/go-test-results.json\n"
        "@@ -1 +1 @@\n-a\n+b\n"
    )
    cases = {
        "org__go-ok": tar_sec + src_sec + rep_sec,
        "org__only-pre": busy_sec + rep_sec,
        "org__hunk-fail": rep_sec + src_sec,
        "org__test-collide": test_collision_sec + mod_sec,
    }
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    ev = tmp_path / "evaluation"
    ev.mkdir()
    (ev / "__init__.py").write_text("", encoding="utf-8")
    (ev / "evaluation.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from launch.core.runtime import SetupRuntime\n"
        "cases = json.loads(Path('cases.json').read_text())\n"
        "for iid, patch in cases.items():\n"
        "    rt = SetupRuntime.from_launch_image('img', iid, 'linux')\n"
        "    rt.apply_patch('test-patch')\n"
        "    rt.apply_patch(patch, verbose=True)\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval"
    guard = sbl_mod._write_patch_apply_guard(str(tmp_path))
    proc = subprocess.run(
        [sys.executable, guard, "--output_dir", str(out_dir)],
        cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    calls = {
        row["iid"]: row["patch"]
        for row in (
            json.loads(line)
            for line in (tmp_path / "calls.jsonl").read_text().splitlines()
        )
    }
    assert calls["org__go-ok"] == src_sec
    assert "org__only-pre" not in calls
    assert calls["org__hunk-fail"] == src_sec
    # Neither a file added by test_patch nor a non-new-file edit is stripped.
    assert calls["org__test-collide"] == test_collision_sec + mod_sec

    go_rec = json.loads(
        (out_dir / "org__go-ok" / "patch_apply.json").read_text()
    )
    assert go_rec == {
        "instance_id": "org__go-ok",
        "applied": True,
        "stripped_preexisting_paths": [
            "go1.24.5.linux-amd64.tar.gz",
            "reports/go-test-results.json",
        ],
    }
    only_rec = json.loads(
        (out_dir / "org__only-pre" / "patch_apply.json").read_text()
    )
    assert only_rec == {
        "instance_id": "org__only-pre",
        "applied": False,
        "empty_after_strip": True,
        "stripped_preexisting_paths": [
            "examples/datasets/busy",
            "reports/go-test-results.json",
        ],
    }
    hunk_rec = json.loads(
        (out_dir / "org__hunk-fail" / "patch_apply.json").read_text()
    )
    assert hunk_rec["applied"] is False
    assert "empty_after_strip" not in hunk_rec


def test_swe_bench_live_launch_scorer_merges_preexisting_and_empty_strip(
    monkeypatch,
):
    monkeypatch.setattr(
        sbl_mod,
        "host_pull_images",
        lambda images, workers=1: {i: {"state": "present"} for i in images},
    )
    rows = [
        {"instance_id": "org__go-ok", "_split": "go", "docker_image": "i:1"},
        {
            "instance_id": "org__rs-empty",
            "_split": "rust",
            "docker_image": "i:2",
        },
    ]

    def _fake_run(cmd, **_kw):
        out = Path(cmd[cmd.index("--output_dir") + 1])
        (out / "org__go-ok").mkdir(parents=True)
        (out / "org__go-ok" / "patch_apply.json").write_text(
            json.dumps(
                {
                    "instance_id": "org__go-ok",
                    "applied": True,
                    "stripped_preexisting_paths": [
                        "go1.24.5.linux-amd64.tar.gz"
                    ],
                }
            )
        )
        (out / "org__rs-empty").mkdir(parents=True)
        (out / "org__rs-empty" / "patch_apply.json").write_text(
            json.dumps(
                {
                    "instance_id": "org__rs-empty",
                    "applied": False,
                    "empty_after_strip": True,
                    "stripped_preexisting_paths": ["test-output.log"],
                }
            )
        )
        (out / "results.json").write_text(
            json.dumps(
                {
                    "submitted": 2,
                    "success": 2,
                    "failure": 0,
                    "empty_patch": 0,
                    "error": 0,
                    "incomplete": 0,
                    "success_ids": ["org__go-ok", "org__rs-empty"],
                    "failure_ids": [],
                    "empty_patch_ids": [],
                    "error_ids": [],
                    "incomplete_ids": [],
                }
            )
        )
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(sbl_mod.subprocess, "run", _fake_run)
    traces = [
        {
            "extra_payload": {"instance_id": "org__go-ok"},
            "agent_patch": (
                "diff --git a/.cache/x b/.cache/x\n+1\n"
                "diff --git a/p.go b/p.go\n+1\n"
            ),
        },
        {
            "extra_payload": {"instance_id": "org__rs-empty"},
            "agent_patch": (
                "diff --git a/test-output.log b/test-output.log\n+1\n"
            ),
        },
    ]
    metrics = {}
    asyncio.run(
        sbl_mod.make_launch_scorer("go", rows, "linux", 2, metrics)(traces)
    )
    assert traces[0]["is_correct"] is True
    assert traces[1]["is_correct"] is False
    assert traces[1]["patch_apply_failed"] is True
    assert traces[0]["stripped_artifact_paths"] == [
        ".cache/x",
        "go1.24.5.linux-amd64.tar.gz",
    ]
    assert traces[1]["stripped_artifact_paths"] == ["test-output.log"]
    assert metrics["stripped_artifact_paths"] == {
        "org__go-ok": [".cache/x", "go1.24.5.linux-amd64.tar.gz"],
        "org__rs-empty": ["test-output.log"],
    }


def test_swe_bench_live_empty_after_strip_does_not_mask_unrecorded_banner(
    tmp_path,
):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "patch_apply.json").write_text(
        json.dumps(
            {"instance_id": "a", "applied": False, "empty_after_strip": True}
        )
    )
    preds = {
        "a": {"model_patch": "diff --git a/log b/log\n+1\n"},
        "b": {"model_patch": "diff --git a/src/b.rs b/src/b.rs\n+1\n"},
    }
    out = (
        "<<<<<<PATCH FAILED TO APPLY CLEANLY\n"
        "error: src/b.rs: fail\n>>>>>>\n"
    )
    assert sbl_mod._detect_patch_apply_failures(str(tmp_path), preds, out) == (
        ["a", "b"],
        False,
    )


# ---------------------------------------------------------------------------
# --list-plugins: explicit PATH required (no implicit cwd execution)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv", [["--list-plugins"], ["--list-plugins", "   "]]
)
def test_list_plugins_requires_explicit_path_without_importing_cwd(
    monkeypatch, tmp_path, argv
):
    marker = tmp_path / "executed.txt"
    (tmp_path / "evil_plugin.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gbench", *argv])
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 2
    assert not marker.exists()


# ---------------------------------------------------------------------------
# agents_last_exam: telemetry opt-out across runner, driver, and Dockerfile
# ---------------------------------------------------------------------------


def test_ale_disables_telemetry_in_command_driver_and_dockerfile(
    monkeypatch, tmp_path
):
    cmd = ale_mod.build_docker_command(
        "/w/spec.json", "/w", "/data", container_name="gbench-ale-test"
    )
    for key, val in ale_mod.TELEMETRY_DISABLE_ENV:
        assert f"{key}={val}" in cmd
    assert dict(ale_mod.TELEMETRY_DISABLE_ENV)["CUA_TELEMETRY_ENABLED"] == (
        "false"
    )
    assert dict(ale_mod.TELEMETRY_DISABLE_ENV)["CUA_TELEMETRY_DISABLED"] == "1"

    df = (REPO / "gbench/docker/agents_last_exam.Dockerfile").read_text(
        encoding="utf-8"
    )
    assert f'org.gbench.ale_harness="{ale_mod.HARNESS_VERSION}"' in df
    assert ale_mod.HARNESS_VERSION == "3"
    assert "/ale-home/.cua/config.toml" in df
    for key, val in ale_mod.TELEMETRY_DISABLE_ENV:
        assert f"{key}={val}" in df

    spec_path = REPO / "gbench/docker/agents_last_exam_run.py"
    mod_spec = importlib.util.spec_from_file_location("ale_run_tel", spec_path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    (data_dir / "dom" / "t1" / "base" / "input").mkdir(parents=True)
    out_dir = tmp_path / "out"
    run_spec = tmp_path / "spec.json"
    run_spec.write_text(
        json.dumps(
            {
                "model_name": "org/m",
                "relay_url": "http://127.0.0.1:9999/v1",
                "data_dir": str(data_dir),
                "output_dir": str(out_dir),
                "task_ids": ["dom/t1"],
                "sandbox_image": ale_mod.SANDBOX_IMAGE_DEFAULT,
            }
        ),
        encoding="utf-8",
    )
    captured_env = {}

    def _fake_run(_cmd, **kw):
        captured_env.update(kw["env"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("CUA_TELEMETRY_ENABLED", "true")
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(sys, "argv", ["ale_run", "--spec", str(run_spec)])
    assert mod.main() == 0
    for key, val in ale_mod.TELEMETRY_DISABLE_ENV:
        assert captured_env[key] == val
