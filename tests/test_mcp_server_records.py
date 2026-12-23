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

"""gbench-mcp's record shape (gbench/mcp_server/records.py)."""

from __future__ import annotations

import pytest

from gbench.mcp_server.records import (
    record_config,
    record_subject,
    summarize_record,
)


def test_an_eval_is_configured_by_its_suite_and_thinking():
    rec = {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "run_shape": {"thinking": True},
    }
    assert record_config(rec) == {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "thinking": True,
    }


@pytest.mark.parametrize("btype", ["serving", "serving_multimodal"])
def test_serving_records_of_a_sweep_keep_apart(btype):
    configs = [
        record_config({"benchmark_type": btype, "batch_size": b})
        for b in (1, 8)
    ]
    assert [c["batch_size"] for c in configs] == ["1", "8"]
    assert configs[0]["multimodal"] is (btype != "serving")


def test_a_golden_record_is_configured_by_its_track():
    rec = {"benchmark_type": "golden", "golden_track": "all"}
    assert record_config(rec) == {
        "benchmark_type": "golden",
        "golden_track": "all",
    }


def test_the_config_leaves_the_subject_out():
    rec = {"benchmark_type": "eval", "eval_name": "ifeval"}
    a = {**rec, "model_name": "org/a", "format": "hf", "subject_id": "sb_a"}
    b = {**rec, "model_name": "org/b", "format": "gguf"}
    assert record_config(a) == record_config(b)
    assert record_subject(a) == {
        "model": "org/a",
        "format": "hf",
        "subject_id": "sb_a",
    }
    assert record_subject(b) == {"model": "org/b", "format": "gguf"}


def test_a_summary_keeps_the_score_with_its_provenance():
    rec = {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "model_name": "org/a",
        "accuracy": 71.0,
        "status": "success",
        "status_reason": None,
        "scaffold_id": "sc_1",
        "leaderboard_comparable": False,
        "leaderboard_comparable_reason": "subset run",
        "category_accuracy": {"big": "table"},
    }
    [out] = summarize_record(rec)
    assert out["status"] == "success" and out["failed"] is False
    assert out["metrics"][0]["value"] == 71.0
    assert out["provenance"] == {
        "scaffold_id": "sc_1",
        "leaderboard_comparable": False,
        "leaderboard_comparable_reason": "subset run",
    }
    assert "reason" not in out and "category_accuracy" not in out


def test_a_failure_carries_its_error():
    rec = {"benchmark_type": "serving", "error": "x" * 5000}
    [out] = summarize_record(rec, failed=True)
    assert out["failed"] is True and out["status"] == "error"
    assert len(out["reason"]) == 1000


def test_a_failed_golden_set_is_a_verdict_not_a_failure():
    rec = {"benchmark_type": "golden", "status": "failed"}
    rec["accuracy_percent"] = 90.9
    [out] = summarize_record(rec)
    assert out["status"] == "failed" and out["failed"] is False


def test_a_specdec_sweep_is_one_summary_per_entry():
    rec = {
        "benchmark_type": "specdec",
        "model": "org/a",
        "status": "success",
        "specdec_config": {"algorithm": "eagle3"},
        "runs": [
            {"draft_length": n, "concurrency": 1, "overall": {}}
            for n in (3, 5)
        ],
    }
    out = summarize_record(rec)
    assert [s["config"]["draft_length"] for s in out] == [3, 5]
    assert {s["config"]["algorithm"] for s in out} == {"eagle3"}
    assert out[0]["subject"]["model"] == "org/a"
