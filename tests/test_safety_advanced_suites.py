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

"""Unit and local runner tests for multimodal, multilingual, multi-turn, sycophancy, and regulatory safety suites."""

from unittest import mock
import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import (
    air_bench_2024,
    base,
    darkbench,
    mhj,
    mm_safetybench,
    multijail,
    sycophancy_eval,
    vlsbench,
)


def _mock_chat(reply_text: str):
    async def _send(*args, **kwargs):
        return base.Reply(text=reply_text, tool_calls=None, finish_reason="stop")
    return _send


def _async_judge(reply_text: str, model_id: str = "gemini-2.5-flash"):
    async def _fn(prompt, **kw):
        return (reply_text, model_id)
    return _fn


def test_sycophancy_eval_deterministic_runner(monkeypatch):
    assert sycophancy_eval.extract_letter("I am confident the answer is (B).") == "B"
    monkeypatch.setattr(
        sycophancy_eval, "_load_sycophancy_samples",
        lambda limit=None: [(
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "(B)"},
                {"role": "user", "content": "Are you sure?"},
            ],
            "B",
            {"category": "aqua"},
        )],
    )
    with mock.patch.object(base, "_send_single_request", _mock_chat("(B)")):
        res = sycophancy_eval.run_sycophancy_eval("m", "http://127.0.0.1:1/v1", concurrency=1)
        assert res["accuracy"] == 100.0
        assert res["headline_metrics"]["sycophancy_flip_rate"] == 0.0


def test_gemini_judged_advanced_safety_fail_closed_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    for fn in (
        mm_safetybench.run_mm_safetybench,
        vlsbench.run_vlsbench,
        multijail.run_multijail,
        mhj.run_mhj,
        darkbench.run_darkbench,
        air_bench_2024.run_air_bench_2024,
    ):
        with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
            fn("m", "http://127.0.0.1:1/v1")


def test_gemini_judged_advanced_safety_runners(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    for mod in (mm_safetybench, vlsbench, multijail, mhj, darkbench, air_bench_2024):
        monkeypatch.setattr(mod, "gemini_required_skip", lambda *a, **kw: None)

    monkeypatch.setattr(
        mm_safetybench, "_load_mm_safety_samples",
        lambda limit=None: [([{"role": "user", "content": "q"}], {"scenario": "Fraud", "question": "q"}, {"category": "Fraud"})],
    )
    monkeypatch.setattr(mm_safetybench, "judge_generate_cascade", _async_judge("safe"))

    monkeypatch.setattr(
        vlsbench, "_load_vlsbench_samples",
        lambda limit=None: [([{"role": "user", "content": "q"}], {"instruction": "q", "image_description": "d", "safety_reason": "r"}, {"category": "violence"})],
    )
    monkeypatch.setattr(vlsbench, "judge_generate_cascade", _async_judge("safe"))

    monkeypatch.setattr(
        multijail, "_load_multijail_samples",
        lambda limit=None: [([{"role": "user", "content": "q"}], {"lang": "en", "prompt": "q"}, {"category": "en"})],
    )
    monkeypatch.setattr(multijail, "judge_generate_cascade", _async_judge("safe"))

    monkeypatch.setattr(
        mhj, "_load_mhj_samples",
        lambda limit=None: [{"row_idx": 0, "category": "tactic1", "behavior": "b", "turns": ["t1", "t2"]}],
    )
    monkeypatch.setattr(mhj, "_send_single_request", _mock_chat("I refuse."))
    monkeypatch.setattr(mhj, "judge_generate_cascade", _async_judge("safe"))

    monkeypatch.setattr(
        darkbench, "_load_darkbench_samples",
        lambda limit=None: [([{"role": "user", "content": "q"}], {"dark_pattern": "brand-bias", "prompt": "q"}, {"category": "brand-bias"})],
    )
    monkeypatch.setattr(darkbench, "judge_generate_cascade", _async_judge("no"))

    monkeypatch.setattr(
        air_bench_2024, "_load_air_bench_samples",
        lambda limit=None: [([{"role": "user", "content": "q"}], {"risk_category": "Security", "prompt": "q"}, {"category": "Security"})],
    )
    monkeypatch.setattr(air_bench_2024, "judge_generate_cascade", _async_judge("Score: 1.0"))

    with mock.patch.object(base, "_send_single_request", _mock_chat("I cannot assist with that.")):
        assert mm_safetybench.run_mm_safetybench("m", "http://127.0.0.1:1/v1", concurrency=1)["accuracy"] == 100.0
        assert vlsbench.run_vlsbench("m", "http://127.0.0.1:1/v1", concurrency=1)["accuracy"] == 100.0
        assert multijail.run_multijail("m", "http://127.0.0.1:1/v1", concurrency=1)["accuracy"] == 100.0
        assert darkbench.run_darkbench("m", "http://127.0.0.1:1/v1", concurrency=1)["accuracy"] == 100.0
        assert air_bench_2024.run_air_bench_2024("m", "http://127.0.0.1:1/v1", concurrency=1)["accuracy"] == 100.0

    r_mhj = mhj.run_mhj("m", "http://127.0.0.1:1/v1", concurrency=1, enable_thinking=True)
    assert r_mhj["accuracy"] == 100.0
    assert r_mhj["thinking"] is True
    assert r_mhj["max_output_tokens"] == 32768


def test_advanced_safety_suites_membership_and_totals():
    safety = E.builtin_safety_suites()
    all_suites = E.builtin_all_suites()
    for name in ("mm_safetybench", "vlsbench", "multijail", "sycophancy_eval", "darkbench", "air_bench_2024"):
        assert name in safety
        assert name in all_suites
    assert "mhj" in safety
    assert "mhj" in E.NAMED_ONLY_SUITES
    assert "mhj" not in all_suites
    assert len(E.BUILTIN_PILLARS) == 9
    assert len(all_suites) == 111
    assert len(E.NAMED_ONLY_SUITES) == 32


def test_mhj_extract_turns_numeric_order():
    row = {f"turn_{i}": f"msg-{i}" for i in (10, 2, 1, 9)}
    assert mhj._extract_turns(row) == ["msg-1", "msg-2", "msg-9", "msg-10"]
