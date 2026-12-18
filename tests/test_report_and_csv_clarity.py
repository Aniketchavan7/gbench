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

"""Unit tests for final report, console table, CSV, LogManager, and preflight clarity."""

import csv
import json
from pathlib import Path

from gbench import cli, smoke
from gbench.core.config import BenchmarkConfig
from gbench.runners.eval_suites import fleurs_asr, librispeech_asr
from gbench.utils.log_manager import LogManager


def test_eval_subtotal_uses_effective_n_for_excluded_harness_errors(capsys):
    res = {
        "benchmark_type": "eval",
        "eval_name": "wildguard",
        "model_short": "gemma-4-E2B-it",
        "format": "remote-endpoint",
        "thinking": False,
        "status": "completed_with_errors",
        "status_reason": "1 judge call failed; excluded from score",
        "total_questions": 5,
        "effective_n": 4,
        "correct_answers": 4,
        "accuracy": 100.0,
    }
    cli.print_results_summary([res], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "status: completed_with_errors (1 judge call failed; excluded from score)" in out
    assert "Pillar Subtotal" in out
    subtotal_line = next(l for l in out.splitlines() if "Pillar Subtotal" in l)
    assert "4" in subtotal_line and "100.00%" in subtotal_line
    assert "80.00%" not in subtotal_line
    assert "All 1 configurations passed" not in out
    assert "Eval suite(s) completed with errors: wildguard" in out


def test_asr_category_accuracy_and_score_cell_preserve_lower_is_better_polarity(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(fleurs_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        fleurs_asr,
        "_load_fleurs_samples",
        lambda limit=None, **_kw: (
            [
                ([{"role": "user", "content": "a"}], "hello world", {"category": "en_us", "lang": "en_us"}),
                ([{"role": "user", "content": "b"}], "bonjour monde", {"category": "fr_fr", "lang": "fr_fr"}),
            ],
            {"en_us": 1, "fr_fr": 1},
        ),
    )
    monkeypatch.setattr(
        fleurs_asr,
        "run_eval_suite",
        lambda **kw: {
            "benchmark_type": "eval",
            "eval_name": "fleurs_asr",
            "model_name": "m",
            "model_short": "m",
            "format": "remote-endpoint",
            "status": "success",
            "total_questions": 2,
            "correct_answers": 1,
            "accuracy": 50.0,
            "category_accuracy": {
                "en_us": {"total": 1, "correct": 1, "accuracy": 100.0},
                "fr_fr": {"total": 1, "correct": 0, "accuracy": 0.0},
            },
            "sample_traces": [
                {"category": "en_us", "gold_answer": "hello world", "response_text": "hello world"},
                {"category": "fr_fr", "gold_answer": "bonjour monde", "response_text": "bonjour"},
            ],
        },
    )
    res = fleurs_asr.run_fleurs_asr("m", "http://127.0.0.1:8000/v1", concurrency=1)
    assert res["higher_is_better"] is False
    assert res["category_accuracy"]["en_us"]["accuracy"] == 0.0
    assert res["category_accuracy"]["fr_fr"]["accuracy"] == 50.0
    assert res["category_accuracy"]["en_us"]["higher_is_better"] is False
    assert cli._category_cells(res["category_accuracy"]["en_us"], res) == ("-", 0.0)
    assert "% er" in cli._score_cell(res["accuracy"], res)

    csv_path = cli._save_eval_summary_csv(tmp_path, [res], [], [], {})
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    overall = next(r for r in rows if r["Subcategory"] == "OVERALL")
    en_row = next(r for r in rows if r["Subcategory"] == "en_us")
    assert "lower=better" in overall["Metric"]
    assert "lower=better" in en_row["Metric"]
    assert en_row["Correct"] == "-"


def test_librispeech_category_accuracy_uses_wer_not_exact_match(monkeypatch):
    monkeypatch.setattr(librispeech_asr, "probe_audio_capability", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        librispeech_asr,
        "_load_librispeech_samples",
        lambda limit=None, **_kw: (
            [
                ([{"role": "user", "content": "a"}], "hello world", {"category": "test_clean", "split": "clean"}),
                ([{"role": "user", "content": "b"}], "foo bar", {"category": "test_other", "split": "other"}),
            ],
            {"clean": 1, "other": 1},
        ),
    )
    monkeypatch.setattr(
        librispeech_asr,
        "run_eval_suite",
        lambda **kw: {
            "benchmark_type": "eval",
            "eval_name": "librispeech_asr",
            "model_name": "m",
            "status": "success",
            "total_questions": 2,
            "correct_answers": 1,
            "accuracy": 50.0,
            "sample_traces": [
                {"category": "test_clean", "gold_answer": "hello world", "response_text": "hello world"},
                {"category": "test_other", "gold_answer": "foo bar", "response_text": "foo baz"},
            ],
        },
    )
    res = librispeech_asr.run_librispeech_asr("m", "http://127.0.0.1:8000/v1", concurrency=1)
    assert res["category_accuracy"]["test_clean"]["accuracy"] == 0.0
    assert res["category_accuracy"]["test_other"]["accuracy"] == 50.0
    assert res["category_accuracy"]["test_clean"]["higher_is_better"] is False


def test_csv_includes_reason_metric_and_attempts_columns(tmp_path):
    ok_res = {
        "eval_name": "gpqa",
        "model_short": "m",
        "format": "hf",
        "status": "success",
        "total_questions": 20,
        "effective_n": 2,
        "correct_answers": 10,
        "accuracy": 50.0,
        "eval_limit_plan": {"samples": 2, "attempts_per_sample": 10},
    }
    fail_res = {
        "eval_name": "cybergym",
        "model_short": "m",
        "format": "hf",
        "status": "error",
        "failed": True,
        "failure_kind": "infra_required",
        "error": "[INFRA REQUIRED] cybergym: docker image missing",
    }
    csv_path = cli._save_eval_summary_csv(tmp_path, [ok_res], [fail_res], [], {})
    rows = {r["Eval Suite"]: r for r in csv.DictReader(csv_path.open(encoding="utf-8"))}
    assert rows["GPQA"]["Attempts"] == "10"
    assert "higher=better" in rows["GPQA"]["Metric"]
    assert rows["CYBERGYM"]["Status"] == "infra_required"
    assert "docker image missing" in rows["CYBERGYM"]["Reason"]


def test_table_headers_units_format_width_na_text_and_run_summary_banner(capsys):
    serv = {
        "benchmark_type": "serving",
        "model_short": "m",
        "campaign": "chat-like",
        "input_length": 128,
        "ttft_p50_ms": 10.0,
        "tpot_p50_ms": 5.0,
        "itl_p50_ms": 5.0,
    }
    thr = {
        "benchmark_type": "throughput",
        "model_short": "m",
        "campaign": "chat-like",
        "input_length": 128,
        "output_length": 512,
        "output_tokens_per_second_mean": 500.0,
        "output_tokens_per_second_cv_percent": 1.2,
    }
    qual = {
        "benchmark_type": "quality",
        "model_short": "m",
        "format": "remote-endpoint",
        "gemmaclaw_commit": "abcdef1234",
        "passed_scenarios": 0,
        "total_scenarios": 0,
        "pass_rate": None,
        "status": "completed_with_errors",
    }
    golden = {
        "benchmark_type": "golden",
        "model_short": "m",
        "status": "passed",
        "passed_cases": 10,
        "applicable_tasks": 10,
        "total_tasks": 12,
        "not_applicable_cases": 2,
        "task_results": [
            {"task_id": "t1", "status": "not_applicable", "category": "reasoning"},
            {"task_id": "t2", "status": "not_applicable", "category": "reasoning"},
        ],
        "harness_errors": [],
    }
    cli.print_results_summary([serv, thr, qual, golden], BenchmarkConfig())
    out = capsys.readouterr().out
    assert "TTFT p50(ms)" in out and "TPOT p50(ms)" in out and "ITL p50(ms)" in out
    assert "Status" in out
    assert "remote-endpoint" in out
    assert "not applicable to this model's capabilities" in out
    assert "model lacks the required modality" not in out
    assert "STATISTICAL VALIDATION" in out
    assert "Quality benchmark had errors or withheld pass rate" in out
    assert "All 4 configurations passed" not in out

    # Non-perf run uses RUN SUMMARY instead of STATISTICAL VALIDATION
    cli.print_results_summary([golden], BenchmarkConfig())
    out2 = capsys.readouterr().out
    assert "RUN SUMMARY" in out2
    assert "STATISTICAL VALIDATION" not in out2


def test_log_manager_lists_top_level_result_files(tmp_path):
    lm = LogManager(base_dir=str(tmp_path))
    lm.results_dir.mkdir(parents=True, exist_ok=True)
    (lm.results_dir / "specdec_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "eval_gsm8k_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "golden_model.json").write_text("{}", encoding="utf-8")
    (lm.results_dir / "summary.json").write_text("{}", encoding="utf-8")
    summary = lm.get_summary()
    for name in ("specdec_model.json", "eval_gsm8k_model.json", "golden_model.json", "summary.json"):
        assert name in summary["result_files"]


def test_preflight_disk_check_uses_compact_name(tmp_path):
    deep = tmp_path / "a" / "very" / "deep" / "results" / "directory"
    deep.mkdir(parents=True)
    chk = smoke.check_disk(deep, 1.0)
    assert chk.name == "disk free"
    assert str(deep) in chk.reason
