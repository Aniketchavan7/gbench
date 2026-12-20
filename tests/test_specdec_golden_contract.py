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

"""Contract and regression tests for SpecDec Golden verification, suite timeout,
OVER_CONTEXT tqdm updates, SkillsBench traceback capture, quick preset, and
Terminal-Bench attempt-count warnings."""

import asyncio
import json
import logging
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from gbench import cli
from gbench.core.config import QUICK_CONFIG, BenchmarkConfig
from gbench.core.models import ModelConfig
from gbench.runners import evals as evals_mod
from gbench.runners import golden as golden_mod
from gbench.runners import specdec as specdec_mod
from gbench.runners.eval_suites import base as base_mod
from gbench.runners.eval_suites import skillsbench as skillsbench_mod
from gbench.runners.eval_suites import terminal_bench as tb_mod


def _golden_summary_from_real_verdict(passed: int, failed: int, errors: int, na: int = 0):
    """Build a summary dict matching GoldenBenchmarkRunner.run()'s exact return schema."""
    counts = {
        golden_mod.STATUS_PASSED: passed,
        golden_mod.STATUS_FAILED: failed,
        golden_mod.STATUS_ERROR: errors,
        golden_mod.STATUS_NOT_APPLICABLE: na,
    }
    total = passed + failed + errors + na
    status, accuracy, applicable = golden_mod._verdict(counts, total)
    return {
        "model": "org/m",
        "requested_model": "org/m",
        "served_model_id": "org/m",
        "served_model_id_source": "cli",
        "served_models": ["org/m"],
        "endpoint": "http://127.0.0.1:8000/v1",
        "scoring_version": golden_mod.SCORING_VERSION,
        "golden_track": "all",
        "status": status,
        "total_tasks": total,
        "applicable_tasks": applicable,
        "passed_cases": passed,
        "failed_cases": failed,
        "error_cases": errors,
        "not_applicable_cases": na,
        "accuracy_percent": accuracy,
        "by_track": {},
        "by_category": {},
        "twin_diagnostics": {},
        "harness_errors": [f"case_{i}: HTTP 400" for i in range(errors)],
        "chat_template_leak_check": {},
        "task_results": [],
    }


@pytest.mark.parametrize(
    ("counts", "expected_status", "expected_failed_flag", "expected_exit"),
    [
        ((10, 0, 0, 2), "passed", False, cli.EXIT_OK),
        ((8, 2, 0, 2), "failed", False, cli.EXIT_MODEL_FAILURE),
        ((6, 0, 4, 2), "error", True, cli.EXIT_HARNESS_ERROR),
    ],
)
def test_specdec_golden_verification_schema_and_exit_codes(
    monkeypatch, tmp_path, counts, expected_status, expected_failed_flag, expected_exit
):
    real_summary = _golden_summary_from_real_verdict(*counts)
    monkeypatch.setattr(golden_mod.GoldenBenchmarkRunner, "run", lambda self, _m: real_summary)

    cfg = BenchmarkConfig(
        remote_endpoint="http://127.0.0.1:8000/v1",
        results_dir=str(tmp_path / "out"),
        specdec=True,
        specdec_algorithm="mtp",
        specdec_draft_length=3,
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        specdec_verify_golden=True,
        specdec_no_baseline=True,
    )
    async def _fake_workload(*_a, **_kw):
        return {
            "overall": {"output_tok_s": 120.0, "tpot_p50_ms": 8.0},
            "per_category": {},
            "num_conversations": 2,
            "metrics_available": True,
        }

    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    monkeypatch.setattr(runner, "_execute_workload", _fake_workload)
    monkeypatch.setattr(
        specdec_mod._endpoint,
        "resolve_served_model",
        lambda *_a, **_kw: SimpleNamespace(served_id="org/m"),
    )

    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    res = runner.run(model)

    gv = res["golden_verification"]
    assert gv["status"] == expected_status
    assert gv["passed"] == real_summary["passed_cases"]
    assert gv["total"] == real_summary["applicable_tasks"]
    assert gv["total_tasks"] == real_summary["total_tasks"]
    assert gv["pass_rate"] == real_summary["accuracy_percent"]
    assert gv["failed"] == real_summary["failed_cases"]
    assert gv["error_cases"] == real_summary["error_cases"]
    assert gv["not_applicable_cases"] == real_summary["not_applicable_cases"]
    assert res["harness_failed"] is expected_failed_flag
    if expected_status == "failed":
        assert "failed" not in res
        assert "status_reason" in res
    else:
        assert res["failed"] is expected_failed_flag
    if expected_failed_flag:
        assert res["failure_kind"] == "golden_verification_error"
        assert "Golden Set verification errored" in res["error"]
    assert cli.run_exit_code([res]) == expected_exit


def test_specdec_managed_server_forwards_tool_and_reasoning_parsers(monkeypatch, tmp_path):
    captured = {}

    class _FakeProc:
        pid = 99999

        def poll(self):
            return None

    def _fake_popen(cmd, **_kw):
        captured["cmd"] = list(cmd)
        return _FakeProc()

    monkeypatch.setattr(specdec_mod, "resolve_server_port", lambda: (18000, "test"))
    monkeypatch.setattr(specdec_mod, "vllm_cli", lambda: ["vllm"])
    monkeypatch.setattr(specdec_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(specdec_mod._process_groups, "track", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        specdec_mod.requests,
        "get",
        lambda *_a, **_kw: SimpleNamespace(status_code=200),
    )

    cfg = BenchmarkConfig(
        results_dir=str(tmp_path),
        tool_call_parser="gemma4",
        reasoning_parser="gemma4",
        vllm_serve_args=["--enforce-eager"],
        specdec_tp_size=1,
    )
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="google/gemma-4-E2B-it", short_name="g4", hf_model_id="google/gemma-4-E2B-it")
    runner._start_managed_vllm_server(model, {"method": "mtp", "num_speculative_tokens": 3})

    cmd = captured["cmd"]
    assert "--enable-auto-tool-choice" in cmd
    assert cmd[cmd.index("--tool-call-parser") + 1] == "gemma4"
    assert cmd[cmd.index("--reasoning-parser") + 1] == "gemma4"
    assert "--enforce-eager" in cmd

    # --reasoning-parser none must NOT be passed to vLLM
    cfg_none = BenchmarkConfig(
        results_dir=str(tmp_path),
        tool_call_parser="gemma4",
        reasoning_parser="none",
        specdec_tp_size=1,
    )
    runner_none = specdec_mod.SpecDecBenchmarkRunner(cfg_none)
    runner_none._start_managed_vllm_server(model, None)
    assert "--reasoning-parser" not in captured["cmd"]


def test_cli_requires_tool_call_parser_for_local_specdec_verify_golden():
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "--models", "google/gemma-4-E2B-it",
            "--specdec-only",
            "--specdec-verify-golden",
            "--num-gpus", "1",
        ])
    assert exc.value.code == 2


def test_print_summary_shows_specdec_golden_verification_even_on_error(capsys):
    res = {
        "benchmark_type": "specdec",
        "model": "org/m",
        "specdec_config": {"algorithm": "mtp", "draft_length": 3, "concurrency": 1},
        "runs": [{
            "draft_length": 3,
            "concurrency": 1,
            "overall": {"output_tok_s": 100.0, "tpot_p50_ms": 9.5},
            "baseline": None,
            "speedup": None,
        }],
        "golden_verification": {
            "status": "error",
            "passed": 6,
            "total": 10,
            "pass_rate": None,
            "error_cases": 4,
        },
        "failed": True,
        "failure_kind": "golden_verification_error",
        "error": "Golden Set verification errored on 4/10 case(s)",
    }
    cli.print_results_summary([res], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "SPECULATIVE DECODING & MTP" in out
    assert "Golden Verification (org/m): ERROR" in out
    assert "6/10 passed" in out
    assert "4 error(s)" in out


def test_suite_timeout_worker_is_daemon_and_does_not_hang_interpreter_exit():
    script = (
        "import time\n"
        "from gbench.runners.evals import _run_with_timeout\n"
        "res = _run_with_timeout('slow_suite', lambda: time.sleep(60), {}, 1, 'm')\n"
        "assert res['status'] == 'timeout' and res['failed'] is True\n"
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 5.0


def test_over_context_sample_updates_tqdm_once(monkeypatch):
    updates = []

    class _FakeBar:
        def update(self, n=1):
            updates.append(n)

        def set_postfix(self, *_a, **_kw):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    async def _always_oversize(*_a, **_kw):
        return None, "OVER_CONTEXT: prompt exceeds model window"

    monkeypatch.setattr(base_mod, "tqdm", lambda *_a, **_kw: _FakeBar())
    monkeypatch.setattr(base_mod, "clamp_to_context_async", _always_oversize)
    monkeypatch.setattr(base_mod, "set_run_knobs", lambda **_kw: None)

    samples = [
        ([{"role": "user", "content": "hi"}], "gold", {"category": "c"}),
        ([{"role": "user", "content": "hello"}], "gold", {"category": "c"}),
    ]
    res = base_mod.run_eval_suite(
        eval_name="unit_over_ctx",
        model_name="m",
        base_url="http://127.0.0.1:9/v1",
        concurrency=2,
        samples=samples,
        eval_fn=lambda *_a, **_kw: False,
        declared_scoring_mode="deterministic",
    )
    assert len(updates) == len(samples)
    assert res["total_questions"] == len(samples)


def test_skillsbench_keeps_error_traceback_and_surfaces_tail(tmp_path):
    assert "error-traceback.txt" in skillsbench_mod.ARTIFACT_ROLLOUT_FILES
    rollout = tmp_path / "work" / "jobs" / "with_skills" / "task_a" / "20260101" / "task_a__1"
    rollout.mkdir(parents=True)
    (rollout / "result.json").write_text(json.dumps({"status": "prepared"}), encoding="utf-8")
    (rollout / "error-traceback.txt").write_text(
        "Traceback (most recent call last):\nRuntimeError: chmod /opt/runtime failed\n",
        encoding="utf-8",
    )
    summary = {"conditions": {"with_skills": {"per_task": {"task_a": None}}}}
    causes = skillsbench_mod.no_reward_causes(str(tmp_path / "work"), summary)
    assert "chmod /opt/runtime failed" in causes["with_skills"]["task_a"]["error_traceback_tail"]

    dest = tmp_path / "kept"
    skillsbench_mod.keep_artifacts(str(tmp_path / "work"), str(dest))
    copied = dest / "with_skills" / "task_a" / "task_a__1" / "error-traceback.txt"
    assert copied.is_file()
    assert "chmod /opt/runtime failed" in copied.read_text(encoding="utf-8")


def test_quick_preset_bounds_serving_prompts_and_stress_defaults():
    assert QUICK_CONFIG.serving_num_prompts_override == 10
    assert QUICK_CONFIG._serving_num_prompts(1) == (10, True)
    assert QUICK_CONFIG.stress_reps == 1
    assert QUICK_CONFIG.stress_certify == "off"
    assert QUICK_CONFIG.stress_max_qps == 32.0


def test_terminal_bench_explicit_attempt_count_one_warns_and_records_note(caplog):
    n_default, src_default = tb_mod.trial_count(1, explicit=False)
    assert n_default == 5
    assert "does not lower it" not in src_default

    n_explicit, src_explicit = tb_mod.trial_count(1, explicit=True)
    assert n_explicit == 5
    assert "--attempt-count 1 is below it and does not lower it" in src_explicit
