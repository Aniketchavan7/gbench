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

"""Unit tests for PR 2A Harbor 0.28.0 suites:
terminal_bench_4, terminal_bench_science, swe_atlas_qna, chartography.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import SANDBOXED_SUITES, SUITES
from gbench.runners.eval_suites import base as B
from gbench.runners.eval_suites import canonical_sync as CS
from gbench.runners.eval_suites import swe_agentic as SA
from gbench.runners.eval_suites import (
    chartography as CH,
    swe_atlas_qna as SAQ,
    terminal_bench as TB,
    terminal_bench_4 as TB4,
    terminal_bench_science as TBS,
)
from gbench.utils import calibrate as CAL
from gbench import smoke as SM


NEW_SUITES = ("terminal_bench_4", "terminal_bench_science", "swe_atlas_qna", "chartography")


class _DummyProc:
    def __init__(self, rc: int = 0):
        self.returncode = rc
        self.stdout = iter([])

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


class _DummyEndpointRelay:
    TIMEOUT_S = 10

    def __init__(self, upstream, bind_host, key=None, name=""):
        self.upstream = upstream
        self.bind_host = bind_host
        self.key = key
        self.name = name
        self.url = "http://127.0.0.1:45678/v1"

    def start(self):
        return self

    def stop(self):
        pass

    def record(self):
        return {"listens": self.url, "name": self.name}


class _DummyGeminiRelay:
    def __init__(self, eval_name, bind_host, *, docs_url=None, name="gemini-relay", **_kw):
        self.eval_name = eval_name
        self.bind_host = bind_host
        self.docs_url = docs_url
        self.name = name
        self.placeholder = "gbench-gemini-relay-" + ("a" * 48)
        self.origin = f"http://{bind_host}:54321"
        self.native_base_url = f"{self.origin}/v1beta"
        self.openai_base_url = f"{self.origin}/v1beta/openai"
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def record(self):
        return {"listens": self.origin, "name": self.name, "harness_errors": {}}


def _write_trial(jobs_dir: str, trial_name: str, task_name: str, reward: float = 1.0) -> None:
    tdir = Path(jobs_dir) / "job" / trial_name
    tdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "trial_name": trial_name,
        "task_name": task_name,
        "verifier_result": {"rewards": {"reward": reward}},
        "agent_result": {"n_output_tokens": 120, "metadata": {"n_episodes": 2}},
    }
    (tdir / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_local_tasks(base_dir: Path, count: int) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        tdir = base_dir / f"task-{i:03d}"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "task.toml").write_text(
            f'[environment]\ndocker_image = "example/img:{i}"\n[metadata]\ncategory = "cat-{i % 2}"\n',
            encoding="utf-8",
        )
    return base_dir


def _stub_harbor_runtime(monkeypatch, tmp_path: Path, popen_fn):
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    TB._VERIFIED_IMAGE.clear()
    TB._VERIFIED_IMAGE.update({"image": TB.HARBOR_IMAGE_DEFAULT, "id": "sha256:test"})
    monkeypatch.setattr(TB, "require_task_metadata_blocked", lambda *a, **kw: None)
    monkeypatch.setattr(
        TB, "prepare_task_images",
        lambda *a, **kw: ({"cached": 1, "of": 1, "download": None},
                          {"images": 1, "present": 1, "pulled": 0, "failed": {}}),
    )
    monkeypatch.setattr(TB.swebench_common, "EndpointRelay", _DummyEndpointRelay)
    monkeypatch.setattr(TB.subprocess, "Popen", popen_fn)
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GBENCH_TB_KEEP_JOBS_DIR", "")
    monkeypatch.setattr(TB.tempfile, "mkdtemp",
                        lambda prefix="gbench_tb_", dir=None: str(
                            (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
                            or (tmp_path / "jobs")))


def test_registration_and_metadata_for_all_four_suites():
    in_pillars = {s for _, su in E.BUILTIN_PILLARS for s in su}
    for name in NEW_SUITES:
        assert name in SUITES
        assert name in SANDBOXED_SUITES
        assert name in SA.AGENT_MAX_TOKENS_SUITES
        assert name in CAL.PER_TASK_NETWORK_SUITES
        assert name in SM.AGENT_SUITES
        assert name in B.ENDPOINT_REJECTION_ATTRIBUTION
        assert name in B.RUN_SHAPING_SUITE_ENV
        assert name in CS.CANONICAL_SYNC
        assert name in in_pillars

    assert "terminal_bench_4" in E.builtin_all_suites()
    assert "terminal_bench_science" in E.builtin_all_suites()
    assert "swe_atlas_qna" in E.builtin_all_suites()
    assert "chartography" not in E.builtin_all_suites()
    assert "chartography" in E.NAMED_ONLY_SUITES
    assert "swe_atlas_qna" in SM.GEMINI_SUITES
    assert "chartography" in SM.GEMINI_SUITES
    assert "terminal_bench_4" not in SM.GEMINI_SUITES
    assert "terminal_bench_science" not in SM.GEMINI_SUITES


def test_dataset_pins_and_defaults():
    assert TB4.DATASET_SPEC == (
        "terminal-bench/terminal-bench@"
        "sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da"
    )
    assert TB4.FULL_TASK_COUNT == 66 and TB4.TERMINAL_BENCH_4_TRIALS == 5
    assert TB4.CPU_ONLY_DATASET_SPEC == (
        "terminal-bench/terminal-bench-cpu-only@"
        "sha256:ff571d9450cd190a7c4b3b5e0d53cb287943c3de493a3c443efceeaf2c7a7a73"
    )
    assert TB4.CPU_ONLY_TASK_COUNT == 63

    assert TBS.DATASET_SPEC == (
        "terminal-bench-science/terminal-bench-science@"
        "sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a"
    )
    assert TBS.FULL_TASK_COUNT == 70 and TBS.TERMINAL_BENCH_SCIENCE_TRIALS == 5

    assert SAQ.DATASET_SPEC == (
        "scale-ai/swe-atlas-qna@"
        "sha256:0e26bc0313ae2fc6f912b67b928e648c7f20d17d91f765f702a93042ce5be0e4"
    )
    assert SAQ.FULL_TASK_COUNT == 124 and SAQ.SWE_ATLAS_QNA_TRIALS == 3

    assert CH.DEFAULT_DATASET == "surgeai/Chartography-v1.1"
    assert CH.DATASET_REF == "af22460580c2e04317a5c0050893d80d4078b936"
    assert CH.FULL_TASK_COUNT == 100 and CH.CHARTOGRAPHY_TRIALS == 1


def test_terminal_bench_4_cpu_only_opt_in_and_run(monkeypatch, tmp_path):
    seen: Dict[str, Any] = {}

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        for i in range(5):
            _write_trial(jobs, f"t0__{i}", "terminal-bench/t0", 1.0 if i < 3 else 0.0)
        return _DummyProc()

    _stub_harbor_runtime(monkeypatch, tmp_path, popen)
    monkeypatch.setattr(TB, "_dataset_task_names", lambda spec: ["terminal-bench/t0", "terminal-bench/t1"])
    monkeypatch.setenv("GBENCH_TB4_CPU_ONLY", "1")

    res = TB4.run_terminal_bench_4("m", "http://127.0.0.1:8000/v1", concurrency=1,
                                   enable_thinking=True, limit=1)
    assert res["eval_name"] == "terminal_bench_4"
    assert res["cpu_only"] is True
    assert res["dataset"] == TB4.CPU_ONLY_DATASET
    assert res["dataset_ref"] == TB4.CPU_ONLY_DATASET_REF
    assert TB4.CPU_ONLY_DATASET_SPEC in seen["cmd"]
    assert res["accuracy"] == 60.0
    assert res["attempts"]["attempts_per_sample"] == 5
    assert res["leaderboard_comparable"] is False
    assert "GBENCH_TB4_CPU_ONLY=1" in res["leaderboard_comparable_reason"]


def test_terminal_bench_science_run_and_merge(monkeypatch, tmp_path):
    seen: Dict[str, Any] = {}

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        for i in range(5):
            _write_trial(jobs, f"sci0__{i}", "terminal-bench-science/sci0", 1.0)
        return _DummyProc()

    _stub_harbor_runtime(monkeypatch, tmp_path, popen)
    monkeypatch.setattr(TB, "_dataset_task_names", lambda spec: ["terminal-bench-science/sci0"])
    monkeypatch.setattr(TBS, "FULL_TASK_COUNT", 1)

    res = TBS.run_terminal_bench_science("m", "http://127.0.0.1:8000/v1", concurrency=1,
                                         enable_thinking=True)
    assert res["eval_name"] == "terminal_bench_science"
    assert TBS.DATASET_SPEC in seen["cmd"]
    assert res["accuracy"] == 100.0
    assert res["status"] == "success"
    assert res["leaderboard_comparable"] is True

    merged = TBS.merge_shards([res])
    assert merged["accuracy"] == 100.0
    assert merged["total_questions"] == 5


def test_swe_atlas_qna_wires_gemini_relay_and_marks_non_comparable(monkeypatch, tmp_path):
    seen: Dict[str, Any] = {}
    relays: List[_DummyGeminiRelay] = []

    def _make_relay(*a, **kw):
        r = _DummyGeminiRelay(*a, **kw)
        relays.append(r)
        return r

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        for i in range(3):
            _write_trial(jobs, f"qa0__{i}", "scale-ai/qa0", 1.0 if i < 2 else 0.0)
        return _DummyProc()

    _stub_harbor_runtime(monkeypatch, tmp_path, popen)
    monkeypatch.setattr(SAQ, "gemini_api_keys", lambda: ["AIza" + "FAKE000000000000000000000000000"])
    monkeypatch.setattr(SAQ, "gemini_key_live_valid", lambda _k: (True, ""))
    monkeypatch.setattr(SAQ, "judge_model_name", lambda: "gemini-3.5-flash")
    monkeypatch.setattr(SAQ.gemini_relay, "network_gateway", lambda *a, **kw: "172.17.0.1")
    monkeypatch.setattr(SAQ.gemini_relay, "GeminiRelay", _make_relay)
    monkeypatch.setattr(TB, "_dataset_task_names", lambda spec: ["scale-ai/qa0"])
    monkeypatch.delenv("GBENCH_SWE_ATLAS_DATASET_DIR", raising=False)

    res = SAQ.run_swe_atlas_qna("m", "http://127.0.0.1:8000/v1", concurrency=1,
                                enable_thinking=True, limit=1)
    assert len(relays) == 1 and relays[0].started and relays[0].stopped
    cmd = seen["cmd"]
    assert SAQ.DATASET_SPEC in cmd
    assert f"EVAL_API_KEY={relays[0].placeholder}" in cmd
    assert f"EVAL_BASE_URL={relays[0].openai_base_url}" in cmd
    assert "EVAL_MODEL=gemini-3.5-flash" in cmd
    assert f"JUDGE_API_KEY={relays[0].placeholder}" in cmd
    assert f"JUDGE_BASE_URL={relays[0].openai_base_url}" in cmd
    assert "JUDGE_MODEL=gemini-3.5-flash" in cmd
    assert "JUDGE_VOTES=3" in cmd
    assert any(
        arg.endswith(
            "/harbor/environments/docker/docker-compose-prebuilt.yaml:ro"
        )
        for arg in cmd
    )
    assert "AIza" not in " ".join(cmd)
    assert res["eval_name"] == "swe_atlas_qna"
    assert res["attempts"]["attempts_per_sample"] == 3
    assert res["leaderboard_comparable"] is False
    assert "Gemini judge" in res["leaderboard_comparable_reason"]
    assert res["judge_relay"] == relays[0].record()


def test_chartography_fails_closed_when_unset_or_under_100_tasks(monkeypatch, tmp_path):
    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    monkeypatch.setattr(CH, "gemini_api_keys", lambda: ["AIza" + "FAKE000000000000000000000000000"])
    monkeypatch.setattr(CH, "gemini_key_live_valid", lambda _k: (True, ""))
    monkeypatch.delenv("GBENCH_CHARTOGRAPHY_DATASET_DIR", raising=False)
    monkeypatch.delenv("GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE", raising=False)

    ok, reason = CH.check_chartography_prerequisites()
    assert not ok and "GBENCH_CHARTOGRAPHY_DATASET_DIR" in reason

    sample_dir = _make_local_tasks(tmp_path / "sample_tasks", 2)
    monkeypatch.setenv("GBENCH_CHARTOGRAPHY_DATASET_DIR", str(sample_dir))
    ok, reason = CH.check_chartography_prerequisites()
    assert not ok and "2 task(s)" in reason and "GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE=1" in reason

    with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
        CH.run_chartography("m", "http://127.0.0.1:8000/v1")

    monkeypatch.setenv("GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE", "1")
    ok, reason = CH.check_chartography_prerequisites()
    assert ok and reason == ""


def test_chartography_sample_run_mounts_local_dir_and_wires_rewardkit_relay(monkeypatch, tmp_path):
    sample_dir = _make_local_tasks(tmp_path / "chartography_sample", 2)
    seen: Dict[str, Any] = {}
    relays: List[_DummyGeminiRelay] = []

    def _make_relay(*a, **kw):
        r = _DummyGeminiRelay(*a, **kw)
        relays.append(r)
        return r

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        _write_trial(jobs, "task-000__0", "task-000", 1.0)
        _write_trial(jobs, "task-001__0", "task-001", 0.0)
        return _DummyProc()

    _stub_harbor_runtime(monkeypatch, tmp_path, popen)
    monkeypatch.setenv("GBENCH_CHARTOGRAPHY_DATASET_DIR", str(sample_dir))
    monkeypatch.setenv("GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE", "1")
    monkeypatch.setattr(CH, "gemini_api_keys", lambda: ["AIza" + "FAKE000000000000000000000000000"])
    monkeypatch.setattr(CH, "gemini_key_live_valid", lambda _k: (True, ""))
    monkeypatch.setattr(CH, "judge_model_name", lambda: "gemini-3.5-flash")
    monkeypatch.setattr(CH.gemini_relay, "network_gateway", lambda *a, **kw: "172.17.0.1")
    monkeypatch.setattr(CH.gemini_relay, "GeminiRelay", _make_relay)

    res = CH.run_chartography("m", "http://127.0.0.1:8000/v1", concurrency=1, enable_thinking=True)
    assert len(relays) == 1 and relays[0].started and relays[0].stopped
    cmd = seen["cmd"]
    abs_dir = os.path.abspath(str(sample_dir))
    assert f"{abs_dir}:{abs_dir}:ro" in cmd
    assert "-p" in cmd and abs_dir in cmd
    assert f"GEMINI_API_KEY={relays[0].placeholder}" in cmd
    assert f"GEMINI_API_BASE={relays[0].native_base_url}" in cmd
    assert relays[0].native_base_url.endswith("/v1beta")
    assert not relays[0].native_base_url.endswith("/")
    assert "REWARDKIT_JUDGE=gemini/gemini-3.5-flash" in cmd
    assert "AIza" not in " ".join(cmd)
    assert res["eval_name"] == "chartography"
    assert res["accuracy"] == 50.0
    assert res["allow_sample"] is True
    assert res["leaderboard_comparable"] is False
    assert "GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE=1" in res["leaderboard_comparable_reason"]
    assert res["judge_relay"] == relays[0].record()


def test_merge_shards_preserves_cpu_only_and_judge_relay_invariants(monkeypatch, tmp_path):
    # CPU-only terminal_bench_4 shards stay leaderboard_comparable=False after merge
    monkeypatch.setattr(TB4, "CPU_ONLY_TASK_COUNT", 2)
    s1 = {
        "eval_name": "terminal_bench_4",
        "cpu_only": True,
        "shard": "1/2",
        "selected_tasks": ["terminal-bench/t0"],
        "expected_trials": 5,
        "harbor_returncode": 0,
        "attempts": {"attempts_requested": 1, "attempts_per_sample": 5, "source": "TB4.1"},
        "setting_deviations": [
            "GBENCH_TB4_CPU_ONLY=1 selected the 63-task CPU-only package"
        ],
        "sample_traces": [
            {"trial_name": f"t0__{i}", "task_name": "terminal-bench/t0", "passed": True}
            for i in range(5)
        ],
        "duration_s": 10.0,
    }
    s2 = {
        "eval_name": "terminal_bench_4",
        "cpu_only": True,
        "shard": "2/2",
        "selected_tasks": ["terminal-bench/t1"],
        "expected_trials": 5,
        "harbor_returncode": 0,
        "attempts": {"attempts_requested": 1, "attempts_per_sample": 5, "source": "TB4.1"},
        "setting_deviations": [
            "GBENCH_TB4_CPU_ONLY=1 selected the 63-task CPU-only package"
        ],
        "sample_traces": [
            {"trial_name": f"t1__{i}", "task_name": "terminal-bench/t1", "passed": i < 3}
            for i in range(5)
        ],
        "duration_s": 12.0,
    }
    merged_tb4 = TB4.merge_shards([s1, s2])
    assert merged_tb4["is_full"] is True
    assert merged_tb4["accuracy"] == 80.0
    assert merged_tb4["leaderboard_comparable"] is False
    assert "GBENCH_TB4_CPU_ONLY=1" in merged_tb4["leaderboard_comparable_reason"]

    # swe_atlas_qna merge preserves judge_relay_by_shard and leaderboard_comparable=False
    monkeypatch.setattr(SAQ, "FULL_TASK_COUNT", 1)
    qa_shard = {
        "eval_name": "swe_atlas_qna",
        "shard": "1/1",
        "selected_tasks": ["scale-ai/qa0"],
        "expected_trials": 3,
        "harbor_returncode": 0,
        "attempts": {"attempts_requested": 1, "attempts_per_sample": 3, "source": "SWE-Atlas"},
        "setting_deviations": ["scored with Gemini judge (gemini-3.5-flash, 3 vote(s))"],
        "judge_relay": {"listens": "http://172.17.0.1:54321", "harness_errors": {}},
        "sample_traces": [
            {"trial_name": f"qa0__{i}", "task_name": "scale-ai/qa0", "passed": True}
            for i in range(3)
        ],
        "duration_s": 5.0,
    }
    merged_qa = SAQ.merge_shards([qa_shard])
    assert merged_qa["leaderboard_comparable"] is False
    assert merged_qa["judge_relay"] is None
    assert merged_qa["judge_relay_by_shard"] == {"1/1": qa_shard["judge_relay"]}


def test_swe_atlas_qna_local_v11_dataset_override(monkeypatch, tmp_path):
    local_dir = _make_local_tasks(tmp_path / "swe_atlas_v11", 2)
    seen: Dict[str, Any] = {}

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        jobs = cmd[cmd.index("--jobs-dir") + 1]
        for t in ("task-000", "task-001"):
            for i in range(3):
                _write_trial(jobs, f"{t}__{i}", t, 1.0)
        return _DummyProc()

    _stub_harbor_runtime(monkeypatch, tmp_path, popen)
    monkeypatch.setenv("GBENCH_SWE_ATLAS_DATASET_DIR", str(local_dir))
    monkeypatch.setenv("GBENCH_SWE_ATLAS_JUDGE_VOTES", "5")
    monkeypatch.setattr(SAQ, "gemini_api_keys", lambda: ["AIza" + "FAKE000000000000000000000000000"])
    monkeypatch.setattr(SAQ, "gemini_key_live_valid", lambda _k: (True, ""))
    monkeypatch.setattr(SAQ, "judge_model_name", lambda: "gemini-3.5-flash")
    monkeypatch.setattr(SAQ.gemini_relay, "network_gateway", lambda *a, **kw: "172.17.0.1")
    monkeypatch.setattr(SAQ.gemini_relay, "GeminiRelay", _DummyGeminiRelay)

    res = SAQ.run_swe_atlas_qna("m", "http://127.0.0.1:8000/v1", concurrency=1, enable_thinking=True)
    abs_dir = os.path.abspath(str(local_dir))
    assert f"{abs_dir}:{abs_dir}:ro" in seen["cmd"]
    assert "-p" in seen["cmd"] and abs_dir in seen["cmd"]
    assert "JUDGE_VOTES=5" in seen["cmd"]
    assert res["judge_votes"] == 5
    assert res["dataset_dir_override"] == abs_dir
    assert "GBENCH_SWE_ATLAS_DATASET_DIR" in res["leaderboard_comparable_reason"]
