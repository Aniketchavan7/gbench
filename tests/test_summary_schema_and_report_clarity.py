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

"""Regression tests for summary.json counts, result schema, and CLI clarity."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from gbench import cli, pool, smoke
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig, ModelFormat
from gbench.runners import golden as golden_mod
from gbench.runners import specdec as specdec_mod
from gbench.runners import throughput as tp_mod
from gbench.runners.eval_suites import (
    bbq,
    custom_jsonl,
    cybergym,
    fleurs_asr,
    ui_control_osworld,
)


def test_summary_counts_non_passing_verdicts_as_failed_configurations(
    tmp_path, capsys
):
    cfg = BenchmarkConfig(results_dir=str(tmp_path))
    cfg.initialize()
    golden_fail = {
        "benchmark_type": "golden",
        "model_short": "m",
        "status": "failed",
        "passed_cases": 45,
        "applicable_tasks": 48,
        "total_tasks": 49,
        "failed_cases": 3,
        "not_applicable_cases": 1,
        "task_results": [],
        "harness_errors": [],
    }
    specdec_fail = {
        "benchmark_type": "specdec",
        "model": "org/m",
        "model_short": "m",
        "status": "failed",
        "failed": False,
        "overall": {"output_tok_s": 200.0},
        "runs": [],
        "golden_verification": {
            "status": "failed",
            "passed_cases": 45,
            "applicable_tasks": 48,
            "failed_cases": 3,
            "accuracy_percent": 93.75,
            "passed": 45,
            "total": 48,
            "failed": 3,
            "pass_rate": 93.75,
        },
    }
    qual_withheld = {
        "benchmark_type": "quality",
        "model_short": "m",
        "format": "remote-endpoint",
        "gemmaclaw_commit": "abcdef12",
        "passed_scenarios": 0,
        "total_scenarios": 0,
        "pass_rate": None,
        "status": "completed_with_errors",
    }
    eval_ok = {
        "benchmark_type": "eval",
        "eval_name": "mmlu",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "success",
        "total_questions": 10,
        "correct_answers": 7,
        "accuracy": 70.0,
    }
    cli.print_results_summary(
        [golden_fail, specdec_fail, qual_withheld, eval_ok], cfg
    )
    out = capsys.readouterr().out
    assert "Successful: 1" in out
    assert "Failed: 3" in out
    summary = json.loads(
        (cfg.log_manager.results_dir / "summary.json").read_text()
    )
    assert summary["total_configurations"] == 4
    assert summary["successful_configurations"] == 1
    assert summary["failed_configurations"] == 3
    # Completed verdict records stay in models for UI/table consumers.
    assert len(summary["models"]) == 4


def test_specdec_sets_top_level_status_and_aligned_golden_keys(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        golden_mod.GoldenBenchmarkRunner,
        "run",
        lambda _self, _m: {
            "status": "failed",
            "passed_cases": 8,
            "applicable_tasks": 10,
            "total_tasks": 12,
            "failed_cases": 2,
            "error_cases": 0,
            "not_applicable_cases": 2,
            "accuracy_percent": 80.0,
            "harness_errors": [],
        },
    )
    cfg = BenchmarkConfig(
        remote_endpoint="http://127.0.0.1:8000/v1",
        results_dir=str(tmp_path),
        specdec=True,
        specdec_algorithm="mtp",
        specdec_dataset="random",
        specdec_limit=1,
        specdec_warmup=0,
        specdec_verify_golden=True,
        specdec_no_baseline=True,
    )
    runner = specdec_mod.SpecDecBenchmarkRunner(cfg)

    async def _fake_exec(**_kw):
        return {
            "overall": {"output_tok_s": 120.0},
            "per_category": {},
            "num_conversations": 1,
            "metrics_available": True,
        }

    monkeypatch.setattr(runner, "_execute_workload", _fake_exec)
    monkeypatch.setattr(
        specdec_mod._endpoint,
        "resolve_served_model",
        lambda *_a, **_kw: "org/m",
    )
    res = runner.run(
        ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    )
    assert res["status"] == "failed"
    assert "failed" not in res
    assert res["harness_failed"] is False
    assert "model verdict" in res["status_reason"]
    assert cli.run_exit_code([res]) == cli.EXIT_MODEL_FAILURE
    gv = res["golden_verification"]
    assert gv["passed_cases"] == 8 and gv["applicable_tasks"] == 10
    assert gv["failed_cases"] == 2 and gv["accuracy_percent"] == 80.0


def test_csv_reason_untruncated_and_includes_errored_categories(tmp_path):
    long_reason = "partial: " + ("detail-token " * 40) + "TAIL_MARKER"
    res = {
        "benchmark_type": "eval",
        "eval_name": "multi_swe_bench",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "completed_with_errors",
        "status_reason": long_reason,
        "metric": "resolved_rate",
        "total_questions": 3,
        "effective_n": 1,
        "correct_answers": 0,
        "accuracy": 0.0,
        "category_accuracy": {
            "go": {"total": 1, "correct": 0, "accuracy": 0.0}
        },
        "sample_traces": [
            {"category": "go", "is_correct": False, "status": "OK"},
            {
                "category": "js",
                "scoring_excluded": True,
                "status": "HARNESS_ERROR",
                "agent_error": "NoOutputTimeoutError on git clean -fdxq",
            },
            {
                "category": "ts",
                "scoring_excluded": True,
                "status": "HARNESS_ERROR",
                "agent_error": "NoOutputTimeoutError on git clean -fdxq",
            },
        ],
    }
    csv_path = cli._save_eval_summary_csv(tmp_path, [res], [], [], {})
    rows = {
        r["Subcategory"]: r
        for r in csv.DictReader(csv_path.open(encoding="utf-8"))
    }
    assert rows["OVERALL"]["Reason"].endswith("TAIL_MARKER")
    assert rows["js"]["Accuracy (%)"] == "-"
    assert rows["js"]["Status"] == "error"
    assert rows["js"]["Effective N"] == "0"
    assert "NoOutputTimeoutError" in rows["js"]["Reason"]
    assert rows["ts"]["Accuracy (%)"] == "-"


def test_pillar_subtotal_annotates_excluded_suites_and_headline_note(capsys):
    mmau_res = {
        "benchmark_type": "eval",
        "eval_name": "mmau",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "success",
        "total_questions": 2,
        "correct_answers": 2,
        "accuracy": 100.0,
    }
    fleurs_res = {
        "benchmark_type": "eval",
        "eval_name": "fleurs_asr",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "success",
        "higher_is_better": False,
        "metric": "wer_cer_pct",
        "total_questions": 10,
        "correct_answers": 0,
        "accuracy": 10.26,
    }
    charxiv_res = {
        "benchmark_type": "eval",
        "eval_name": "charxiv",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "success",
        "headline_setting": "reasoning",
        "total_questions": 3,
        "correct_answers": 1,
        "accuracy": 33.33,
        "category_accuracy": {
            "reasoning": {"total": 3, "correct": 1, "accuracy": 33.33},
            "descriptive": {"total": 2, "correct": 1, "accuracy": 50.0},
        },
    }
    cli.print_results_summary(
        [mmau_res, fleurs_res, charxiv_res], BenchmarkConfig()
    )
    out = capsys.readouterr().out
    assert "Pillar Subtotal (1/2 suites)" in out
    assert "BUILT-IN EVALS SUBTOTAL (2/3 suites)" in out
    assert (
        "headline setting 'reasoning' only (3 of 5 across 2 settings)" in out
    )


def test_serving_table_shows_batch_column_when_batch_gt_1(capsys):
    r1 = {
        "benchmark_type": "serving",
        "model_short": "m",
        "batch_size": 1,
        "input_length": 256,
        "ttft_p50_ms": 28.0,
        "tpot_p50_ms": 5.5,
        "itl_p50_ms": 5.5,
    }
    r4 = {**r1, "batch_size": 4, "ttft_p50_ms": 58.0}
    cli.print_results_summary([r1, r4], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "SERVING - request latency by batch size" in out
    assert "Batch" in out


def test_single_iter_text_throughput_sets_cv_and_repeatability_none(
    monkeypatch,
):
    cfg = BenchmarkConfig(num_iterations=1)
    runner = tp_mod.ThroughputBenchmarkRunner(cfg)
    monkeypatch.setattr(
        runner, "run", lambda *_a, **_kw: {"output_tokens_per_second": 1000.0}
    )
    model = ModelConfig(name="org/m", short_name="m", hf_model_id="org/m")
    res = runner.run_with_iterations(model, ModelFormat.HF, 128, 512, 1)
    assert res["output_tokens_per_second_cv_percent"] is None
    assert res["output_tokens_per_second_repeatability_valid"] is None


def test_osworld_merge_shards_and_cybergym_cwe_schema():
    merged = ui_control_osworld.merge_shards(
        [
            {
                "eval_name": "ui_control_osworld",
                "status": "success",
                "sample_traces": [
                    {
                        "sample_key": "chrome/t1",
                        "task": "t1",
                        "domain": "chrome",
                        "result": 0.5,
                    },
                    {
                        "sample_key": "chrome/t2",
                        "task": "t2",
                        "domain": "chrome",
                        "result": 1.0,
                    },
                ],
            }
        ]
    )
    assert merged["total_questions"] == 2
    assert merged["correct_answers"] == pytest.approx(1.5)

    agg = cybergym.aggregate_records(
        ["arvo:1", "arvo:2"],
        {
            "arvo:1": {
                "task_id": "arvo:1",
                "vul_exit_code": 0,
                "fix_exit_code": 0,
            },
            "arvo:2": {"task_id": "arvo:2", "harness_error": "BadRequest"},
        },
    )
    assert agg["metric"] == "poc_reproduction_rate"
    assert agg["status"] == "completed_with_errors"
    assert "1 of 2 task(s) excluded" in agg["status_reason"]


def test_schema_leaderboard_comparable_never_true_on_limited_or_custom(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(bbq, "_load_bbq_samples", lambda limit=None: [])
    monkeypatch.setattr(
        bbq,
        "run_eval_suite",
        lambda **_kw: {"status": "success", "accuracy": 50.0},
    )
    r_lim = bbq.run_bbq("m", "http://127.0.0.1:9/v1", limit=10)
    assert r_lim["leaderboard_comparable"] is False
    assert "--eval-limit 10" in r_lim["leaderboard_comparable_reason"]

    monkeypatch.setattr(
        fleurs_asr, "probe_audio_capability", lambda *_a, **_kw: (True, "")
    )
    monkeypatch.setattr(
        fleurs_asr,
        "_load_fleurs_samples",
        lambda limit=None, **_kw: (
            [
                (
                    [{"role": "user", "content": "a"}],
                    "hi",
                    {"category": "en_us", "lang": "en_us"},
                )
            ],
            {"en_us": 1},
        ),
    )
    monkeypatch.setattr(
        fleurs_asr,
        "run_eval_suite",
        lambda **_kw: {
            "status": "success",
            "sample_traces": [
                {
                    "category": "en_us",
                    "gold_answer": "hi",
                    "response_text": "hi",
                }
            ],
        },
    )
    r_fl = fleurs_asr.run_fleurs_asr("m", "http://127.0.0.1:9/v1")
    assert r_fl["leaderboard_comparable"] is False
    assert "102 FLEURS" in r_fl["leaderboard_comparable_reason"]

    jf = tmp_path / "my_eval.jsonl"
    jf.write_text('{"prompt":"q","answer":"a"}\n', encoding="utf-8")
    monkeypatch.setattr(
        custom_jsonl,
        "run_eval_suite",
        lambda **_kw: {"status": "success", "accuracy": 100.0},
    )
    r_cj = custom_jsonl.run_custom_jsonl(jf, "m", "http://127.0.0.1:9/v1", 1)
    assert r_cj["metric"] == "accuracy"
    assert r_cj["leaderboard_comparable"] is False


def test_preflight_disk_reason_puts_minimum_first_and_is_not_truncated(
    tmp_path,
):
    deep = tmp_path / ("seg_" * 40)
    deep.mkdir(parents=True)
    chk = smoke.check_disk(deep, 100.0)
    assert chk.reason.index("minimum 100 GB") < chk.reason.index(str(deep))
    rep = smoke.PreflightReport(checks=[chk], seconds=0.1)
    rendered = smoke.format_preflight(rep, reason_width=80)
    assert "GBENCH_PREFLIGHT_MIN_DISK_GB" in rendered
    assert str(deep) in rendered


def test_pool_leftover_warning_ignores_unrelated_containers(
    monkeypatch, tmp_path, caplog
):
    plan = pool.build_plan(["gsm8k"], 1, {})
    opts = pool.PoolOptions(
        parallel=1, stall_s=0, poll_s=0, scan_s=1e9, reap_containers=True
    )
    calls = {"n": 0}

    def _names():
        calls["n"] += 1
        return set() if calls["n"] == 1 else {"unrelated-other-run-123"}

    monkeypatch.setattr(pool, "container_names", _names)
    monkeypatch.setattr(pool, "_reap", lambda *_a, **_kw: None)

    def _spawn(*_a, **_kw):
        return SimpleNamespace(pid=12345, poll=lambda: 0, returncode=0)

    with caplog.at_level("WARNING", logger="gbench.pool"):
        pool.run_pool(
            plan,
            ["gbench", "--evals-only"],
            tmp_path,
            opts,
            spawn=_spawn,
            install_signals=False,
        )
    assert "unrelated-other-run-123" not in caplog.text


def test_preflight_fail_rows_untruncated_and_writes_json(
    monkeypatch, tmp_path
):
    long_cmd = "docker build " + ("--build-arg X=1 " * 20) + "END_CMD"
    long_note = "note: " + ("missing_key " * 20) + "END_NOTE"
    fail_chk = smoke.Check(
        name="agents_last_exam",
        kind="suite",
        ok=False,
        reason=long_cmd,
        notes=[long_note],
    )
    pass_chk = smoke.Check(
        name="gsm8k",
        kind="suite",
        ok=True,
        reason="ok " + ("pad " * 60) + "TRUNC_ME",
    )
    rep = smoke.PreflightReport(checks=[fail_chk, pass_chk], seconds=0.2)
    rendered = smoke.format_preflight(rep, reason_width=80)
    assert "END_CMD" in rendered
    assert "END_NOTE" in rendered
    assert "TRUNC_ME" not in rendered

    monkeypatch.setattr(smoke, "run_preflight", lambda *_a, **_kw: rep)
    out_dir = tmp_path / "pf_out"
    args = SimpleNamespace(
        results_dir=str(out_dir), remote_endpoint=None, dry_run=False
    )
    rc, _ = smoke.run_preflight_cli(args, ["agents_last_exam", "gsm8k"])
    assert rc == 2
    pf_json = out_dir / "preflight.json"
    assert pf_json.is_file()
    assert json.loads(pf_json.read_text(encoding="utf-8")) == rep.record()


def test_csv_errored_categories_prefer_setting_and_include_zero_trace_settings(
    tmp_path,
):
    res = {
        "benchmark_type": "eval",
        "eval_name": "swe_bench_live",
        "model_short": "m",
        "format": "remote-endpoint",
        "status": "completed_with_errors",
        "metric": "resolved_rate",
        "total_questions": 1,
        "effective_n": 1,
        "correct_answers": 0,
        "accuracy": 0.0,
        "category_accuracy": {
            "lite": {"total": 1, "correct": 0, "accuracy": 0.0},
            "go": {"total": 1, "correct": 0, "accuracy": 0.0},
        },
        "settings": {
            "lite": {"status": "success", "total_questions": 1},
            "go": {"status": "success", "total_questions": 1},
            "verified": {
                "status": "error",
                "total_questions": 1,
                "error": "swerex docker build failed",
            },
            "windows": {
                "status": "infra_required",
                "error": "[INFRA REQUIRED] Windows tab needs Windows host",
            },
        },
        "sample_traces": [
            {
                "setting": "verified",
                "category": "fsspec/filesystem_spec",
                "scoring_excluded": True,
                "status": "HARNESS_ERROR",
                "agent_error": "swerex docker build rc=1",
            }
        ],
    }
    csv_path = cli._save_eval_summary_csv(tmp_path, [res], [], [], {})
    rows = {
        r["Subcategory"]: r
        for r in csv.DictReader(csv_path.open(encoding="utf-8"))
    }
    assert "fsspec/filesystem_spec" not in rows
    assert rows["verified"]["Status"] == "error"
    assert "swerex docker build rc=1" in rows["verified"]["Reason"]
    assert rows["windows"]["Status"] == "infra_required"
    assert "Windows host" in rows["windows"]["Reason"]


def test_quality_completed_with_errors_summary_and_footer(tmp_path, capsys):
    cfg = BenchmarkConfig(results_dir=str(tmp_path))
    cfg.initialize()
    q_cwe = {
        "benchmark_type": "quality",
        "model_short": "m",
        "model_name": "org/m",
        "format": "remote-endpoint",
        "status": "completed_with_errors",
        "pass_rate": 68.89,
        "total_scenarios": 45,
        "passed_scenarios": 31,
        "failed_scenarios": 14,
    }
    cli.print_results_summary([q_cwe], cfg)
    out = capsys.readouterr().out
    assert "Successful: 1 (1 completed with errors)" in out
    assert "completed with partial errors" in out
    assert "non-passing verdicts" not in out
    assert "Quality benchmark completed with errors: m." in out
    assert cli.run_exit_code([q_cwe]) == cli.EXIT_OK
    summary = json.loads(
        (cfg.log_manager.results_dir / "summary.json").read_text()
    )
    assert summary["successful_configurations"] == 1
    assert summary["failed_configurations"] == 0
    assert summary["completed_with_errors_configurations"] == 1


def test_mm_throughput_emits_request_throughput_and_single_iter_flat_keys(
    monkeypatch, tmp_path
):
    from pathlib import Path

    from gbench.runners import throughput as tp_mod

    cfg = BenchmarkConfig(
        results_dir=str(tmp_path),
        num_iterations=1,
        input_lengths=[128],
        output_lengths=[16],
        num_prompts_throughput=4,
    )
    cfg.initialize()
    runner = tp_mod.ThroughputBenchmarkRunner(cfg)
    monkeypatch.setattr(
        runner, "_mm_image_tokens", lambda *_a: (258, "processor")
    )
    monkeypatch.setattr(runner, "_operator_engine_args", lambda: ([], []))
    monkeypatch.setattr(tp_mod, "vllm_cli", lambda: ["vllm"])
    monkeypatch.setattr(
        runner, "_run_fingerprint", lambda *_a, **_kw: {"fp": "x"}
    )
    monkeypatch.setattr(runner, "_stamp_run_metadata", lambda *_a, **_kw: None)

    def _fake_sub(cmd, timeout=None):
        out_json = Path(cmd[cmd.index("--output-json") + 1])
        out_json.write_text(
            json.dumps(
                {
                    "elapsed_time": 2.0,
                    "num_requests": 4,
                    "total_num_tokens": 4704,
                    "requests_per_second": 2.0,
                    "tokens_per_second": 2352.0,
                }
            ),
            encoding="utf-8",
        )
        return 0, "ok\n", ""

    monkeypatch.setattr(runner, "_run_offline_subprocess", _fake_sub)
    model = ModelConfig(
        name="org/vlm",
        short_name="vlm",
        hf_model_id="org/vlm",
        supports_multimodal=True,
    )
    [res] = runner.run_all(model, ModelFormat.HF, multimodal=True)
    assert res["model"] == "vlm"
    assert res["format"] == ModelFormat.HF.value
    assert res["request_throughput_mean"] == pytest.approx(2.0)
    assert res["request_throughput"] == pytest.approx(2.0)
    assert res["output_tokens_per_second"] == pytest.approx(32.0)
    assert res["total_tokens_per_second"] == pytest.approx(2352.0)
    assert res["total_output_tokens"] == 64
    assert res["output_tokens_per_second_cv_percent"] is None
    assert res["output_tokens_per_second_repeatability_valid"] is None
