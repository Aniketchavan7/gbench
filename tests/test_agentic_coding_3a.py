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

"""Unit tests for PR 3A agentic coding suites: deepswe and programbench."""

from pathlib import Path
from unittest import mock

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import SUITES, SANDBOXED_SUITES
from gbench.runners.eval_suites import deepswe, programbench
from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC


# --------------------------------------------------------------------------- #
# Registration contracts
# --------------------------------------------------------------------------- #
def test_pr3a_suites_registered_and_named_only():
    for name in ("deepswe", "programbench"):
        assert name in SUITES
        assert name in SANDBOXED_SUITES
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()
        assert name in CANONICAL_SYNC


# --------------------------------------------------------------------------- #
# deepswe
# --------------------------------------------------------------------------- #
def _make_harbor_tasks(root: Path, count: int, nested: bool = False) -> Path:
    base = root / "tasks" if nested else root
    base.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        tdir = base / f"task_{i:03d}"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "task.toml").write_text(f'name = "task_{i:03d}"\n', encoding="utf-8")
    return root


def test_deepswe_prereqs_fail_closed_when_env_unset(monkeypatch):
    monkeypatch.delenv(deepswe.DATASET_DIR_ENV, raising=False)
    monkeypatch.delenv(deepswe.ALLOW_SAMPLE_ENV, raising=False)
    with mock.patch.object(deepswe._tb, "check_terminal_bench_prerequisites", return_value=(True, "")):
        ok, reason = deepswe.check_deepswe_prerequisites()
    assert not ok
    assert deepswe.DATASET_DIR_ENV in reason


def test_deepswe_prereqs_fail_closed_when_fewer_than_113_tasks(tmp_path, monkeypatch):
    _make_harbor_tasks(tmp_path, 3, nested=True)
    monkeypatch.setenv(deepswe.DATASET_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(deepswe.ALLOW_SAMPLE_ENV, raising=False)
    with mock.patch.object(deepswe._tb, "check_terminal_bench_prerequisites", return_value=(True, "")):
        ok, reason = deepswe.check_deepswe_prerequisites()
    assert not ok
    assert "3 task(s)" in reason
    assert deepswe.ALLOW_SAMPLE_ENV in reason


def test_deepswe_prereqs_pass_with_allow_sample_and_nested_tasks_dir(tmp_path, monkeypatch):
    _make_harbor_tasks(tmp_path, 3, nested=True)
    monkeypatch.setenv(deepswe.DATASET_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(deepswe.ALLOW_SAMPLE_ENV, "1")
    with mock.patch.object(deepswe._tb, "check_terminal_bench_prerequisites", return_value=(True, "")):
        ok, reason = deepswe.check_deepswe_prerequisites()
    assert ok, reason
    assert deepswe.dataset_dir() == str((tmp_path / "tasks").resolve())


def test_deepswe_run_delegates_to_harbor_without_gemini_judge(tmp_path, monkeypatch):
    _make_harbor_tasks(tmp_path, 2, nested=False)
    monkeypatch.setenv(deepswe.DATASET_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(deepswe.ALLOW_SAMPLE_ENV, "1")
    captured = {}

    def fake_run(spec, model_name, base_url, **kwargs):
        captured["spec"] = spec
        return {"eval_name": "deepswe", "status": "success", "accuracy": 50.0,
                "leaderboard_comparable": not spec.extra_comparability_reasons}

    with mock.patch.object(deepswe._tb, "check_terminal_bench_prerequisites", return_value=(True, "")), \
         mock.patch.object(deepswe._tb, "run_harbor_suite", side_effect=fake_run):
        res = deepswe.run_deepswe("m", "http://127.0.0.1:8000/v1", concurrency=2)

    spec = captured["spec"]
    assert spec.suite_name == "deepswe"
    assert spec.dataset_ref == deepswe.DATASET_REF
    assert spec.verifier_env == ()
    assert spec.dataset_path_override == str(tmp_path.resolve())
    assert spec.extra_comparability_reasons
    assert res["leaderboard_comparable"] is False


def test_deepswe_run_raises_infra_required_when_prereqs_fail(monkeypatch):
    monkeypatch.delenv(deepswe.DATASET_DIR_ENV, raising=False)
    with mock.patch.object(deepswe._tb, "check_terminal_bench_prerequisites", return_value=(True, "")):
        with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
            deepswe.run_deepswe("m", "http://127.0.0.1:8000/v1")


def test_deepswe_rewrites_legacy_allow_internet_false_to_phase_policies(tmp_path):
    src = (
        'schema_version = "1.1"\n'
        "[verifier]\ntimeout_sec = 1800.0\n"
        "[agent]\ntimeout_sec = 5400.0\n"
        "[environment]\nallow_internet = false\n"
    )
    out = deepswe._rewrite_task_toml_for_offline_agent(src)
    import tomllib
    parsed = tomllib.loads(out)
    assert "allow_internet" not in parsed["environment"]
    assert parsed["environment"]["network_mode"] == "public"
    assert parsed["agent"]["network_mode"] == "no-network"
    assert parsed["verifier"]["network_mode"] == "no-network"

    td = tmp_path / "t1"
    td.mkdir()
    (td / "task.toml").write_text(src, encoding="utf-8")
    with deepswe._staged_dataset_dir(str(tmp_path), ["t1"]) as staged:
        assert staged != str(tmp_path)
        assert 'network_mode = "no-network"' in (Path(staged) / "t1" / "task.toml").read_text()
    # Original task.toml is never mutated.
    assert (td / "task.toml").read_text(encoding="utf-8") == src


# --------------------------------------------------------------------------- #
# programbench
# --------------------------------------------------------------------------- #
def test_programbench_prereqs_check_pinned_labels(monkeypatch):
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(programbench, "_image_labels", return_value=(True, {
             "org.gbench.programbench_commit": "wrong",
             "org.gbench.programbench_mini_swe_agent": programbench.MINI_SWE_AGENT_COMMIT,
         })):
        ok, reason = programbench.check_programbench_prerequisites()
    assert not ok
    assert programbench.HARNESS_COMMIT in reason


def test_programbench_prereqs_pass_with_matching_labels():
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(programbench, "_image_labels", return_value=(True, {
             "org.gbench.programbench_commit": programbench.HARNESS_COMMIT,
             "org.gbench.programbench_mini_swe_agent": programbench.MINI_SWE_AGENT_COMMIT,
         })):
        ok, reason = programbench.check_programbench_prerequisites()
    assert ok, reason


def test_programbench_parse_and_aggregate_and_merge():
    rec_pass = programbench.parse_eval_record("inst-1", {
        "instance_id": "inst-1", "resolved": True, "tests_passed": 4, "tests_total": 4,
    })
    rec_partial = programbench.parse_eval_record("inst-2", {
        "instance_id": "inst-2", "passed_tests": ["t1"], "failed_tests": ["t2", "t3", "t4"],
    })
    assert rec_pass["resolved"] is True and rec_pass["test_pass_rate"] == 100.0
    assert rec_partial["resolved"] is False and rec_partial["test_pass_rate"] == 25.0

    agg1 = programbench.aggregate_records(["inst-1", "inst-2"], {
        "inst-1": {"resolved": True, "tests_passed": 4, "tests_total": 4},
        "inst-2": {"passed_tests": ["t1"], "failed_tests": ["t2", "t3", "t4"]},
    })
    assert agg1["accuracy"] == 50.0
    assert agg1["mean_test_pass_rate"] == 62.5
    assert agg1["status"] == "success"

    agg2 = programbench.aggregate_records(["inst-3"], {
        "inst-3": {"resolved": True, "tests_passed": 2, "tests_total": 2},
    })
    merged = programbench.merge_shards([agg1, agg2])
    assert merged["scored_tasks"] == 3
    assert merged["correct_answers"] == 2
    assert merged["accuracy"] == 66.67
    assert merged["merged_shards"] == 2
    assert merged["leaderboard_comparable"] is False


def test_programbench_withholds_accuracy_when_all_harness_errors():
    agg = programbench.aggregate_records(["inst-1"], {})
    assert agg["accuracy"] is None
    assert agg["status"] == "error"
    assert "missing_eval_report" in agg["harness_errors"]


def test_programbench_docker_command_mounts_socket_and_spec():
    cmd = programbench.build_docker_command("/tmp/work/spec.json", "/tmp/work", img="gbench-programbench:test")
    assert "/var/run/docker.sock:/var/run/docker.sock" in cmd
    assert "/tmp/work:/tmp/work" in cmd
    assert "--spec" in cmd and "/tmp/work/spec.json" in cmd
