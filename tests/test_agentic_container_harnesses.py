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

"""Regression tests for agentic container harnesses (SkillsBench, Harbor, CyberGym, ALE)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

from gbench.runners.eval_suites import agents_last_exam as ALE
from gbench.runners.eval_suites import base as B
from gbench.runners.eval_suites import cybergym as CG
from gbench.runners.eval_suites import skillsbench as SB
from gbench.runners.eval_suites import terminal_bench as TB

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(rel: str, name: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# SkillsBench: BenchFlow /opt/runtime umask 022 patch & security check
# ---------------------------------------------------------------------------

def test_skillsbench_runtime_umask_patch_pins_and_shell_semantics(tmp_path):
    patch_path = REPO_ROOT / "gbench" / "docker" / "skillsbench_benchflow_runtime_umask.patch"
    df_path = REPO_ROOT / "gbench" / "docker" / "skillsbench.Dockerfile"
    patch_text = patch_path.read_text(encoding="utf-8")
    df_text = df_path.read_text(encoding="utf-8")

    assert patch_text.isascii()
    assert "--- a/benchflow/agents/install.py\n+++ b/benchflow/agents/install.py\n" in patch_text
    assert "--- a/benchflow/agents/registry.py\n+++ b/benchflow/agents/registry.py\n" in patch_text
    assert 'umask 022 && mkdir -p {_AGENT_UV_ROOT} && ' in patch_text
    assert 'umask 022 && mkdir -p /opt/runtime && ' in patch_text
    # Must NEVER weaken security via chmod go-w on a potentially pre-existing directory.
    assert "chmod" not in patch_text

    assert "COPY skillsbench_benchflow_runtime_umask.patch" in df_text
    assert "b24b8c41c27cdac65b4fab7acbf9dd3cc462c9392c31ad4d8dd677ba6a1f6269" in df_text
    assert "38ab8a11d9bdb06321adddc78a8a9c031e9140649ef923cd2ab1473ac02ae01f" in df_text
    assert "7595d5f5f7d9d08b45c575ff7334d6d78efa2d2645e51b8b8982d81c865221b6" in df_text
    assert "rc={prepared.return_code}" in patch_text
    assert SB.HARNESS_VERSION == "11" and SB._IMAGE_DEFAULT == "gbench-skillsbench:9a1f4dd5-h11"

    # Simulate host dockerd umask 0000:
    # 1) Fresh directory created under `umask 022 && mkdir -p` has mode 0755 (not group/world writable).
    fresh = tmp_path / "fresh_root" / "agents"
    subprocess.run(
        ["sh", "-c", f"umask 0000; umask 022 && mkdir -p '{fresh}'"],
        check=True,
    )
    assert (fresh.parent.stat().st_mode & 0o022) == 0
    assert (fresh.stat().st_mode & 0o022) == 0

    # 2) Pre-existing tampered 0777 directory is NOT repaired by `umask 022 && mkdir -p`,
    #    so BenchFlow's root_only_tree_check still rejects it.
    tampered = tmp_path / "tampered_root"
    tampered.mkdir(mode=0o777)
    os.chmod(tampered, 0o777)
    subprocess.run(
        ["sh", "-c", f"umask 0000; umask 022 && mkdir -p '{tampered}/agents'"],
        check=True,
    )
    assert (tampered.stat().st_mode & 0o022) == 0o022


# ---------------------------------------------------------------------------
# Terminal-Bench / Harbor: real max_model_len -> --agent-kwarg model_info
# ---------------------------------------------------------------------------

def test_harbor_model_info_computes_exact_input_and_output_budgets(monkeypatch):
    monkeypatch.setattr(B, "_RUN_KNOBS", {})
    assert TB.harbor_model_info(0, 16384) is None

    monkeypatch.setattr(B, "_RUN_KNOBS", {"max_model_len": 131072})
    # Relay fills 16384 max_tokens when turn_cap=0 -> max_input_tokens = 131072 - 16384 = 114688
    mi = TB.harbor_model_info(0, 16384)
    assert mi == {
        "max_input_tokens": 114688,
        "max_output_tokens": 16384,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }

    # Explicit GBENCH_TB_TURN_MAX_TOKENS=32768 overrides relay_max_tokens
    mi_turn = TB.harbor_model_info(32768, 16384)
    assert mi_turn["max_input_tokens"] == 98304
    assert mi_turn["max_output_tokens"] == 32768

    # Uncapped run (GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0 and turn_cap=0) -> full window
    mi_uncapped = TB.harbor_model_info(0, None)
    assert mi_uncapped["max_input_tokens"] == 131072
    assert mi_uncapped["max_output_tokens"] == 131072

    # Edge case: reserved_output >= max_model_len -> never produces <= 0 input tokens
    mi_edge = TB.harbor_model_info(0, 200000)
    assert mi_edge["max_input_tokens"] == 131072
    assert mi_edge["max_output_tokens"] == 131072

    # Bool is a subclass of int in Python; must never be accepted as max_model_len.
    monkeypatch.setattr(B, "_RUN_KNOBS", {"max_model_len": True})
    assert TB.harbor_model_info(0, 16384) is None


def test_run_terminal_bench_wires_model_info_end_to_end(monkeypatch, tmp_path):
    """Verify run_terminal_bench passes --agent-kwarg model_info=... and preserves comparability."""
    import contextlib

    captured_cmds: List[List[str]] = []

    class _FakeRelay:
        TIMEOUT_S = 3600
        _fill_max_tokens = 16384

        def __init__(self, endpoint, host, key=None, name=""):
            self.url = "http://127.0.0.1:41999/v1"

        def start(self):
            return self

        def stop(self):
            return None

        def record(self):
            return {"active": True, "url": self.url}

    def _fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        # Locate jobs_dir right after "--jobs-dir" in the command list.
        jdir = Path(cmd[cmd.index("--jobs-dir") + 1])
        trial_dir = jdir / "job-1" / "sample-task__1"
        trial_dir.mkdir(parents=True, exist_ok=True)
        (trial_dir / "result.json").write_text(json.dumps({
            "trial_name": "sample-task__1",
            "task_name": "sample-task",
            "task_id": "sample-task",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "agent_result": {"metadata": {"n_episodes": 1}},
        }), encoding="utf-8")

        class _Proc:
            returncode = 0
            stdout = iter(["done\n"])

            def poll(self):
                return 0

            def wait(self):
                return 0

        return _Proc()

    @contextlib.contextmanager
    def _fake_jobs_dir():
        d = tmp_path / f"jobs_{len(captured_cmds)}"
        d.mkdir(parents=True, exist_ok=True)
        yield str(d)

    monkeypatch.setattr(TB, "check_terminal_bench_prerequisites", lambda: (True, ""))
    monkeypatch.setattr(TB, "_VERIFIED_IMAGE", {
        "image": TB.HARBOR_IMAGE_DEFAULT,
        "id": "sha256:test",
        "labels": dict(TB.HARBOR_IMAGE_LABELS),
    })
    monkeypatch.setattr(TB, "require_task_metadata_blocked", lambda *a, **k: None)
    monkeypatch.setattr(TB, "prepare_task_images", lambda *a, **k: (str(tmp_path), {}))
    monkeypatch.setattr(TB, "_prepare_harbor_cache", lambda: None)
    monkeypatch.setattr(TB, "attribute_dns_failures", lambda *a, **k: None)
    monkeypatch.setattr(TB, "_jobs_dir", _fake_jobs_dir)
    monkeypatch.setattr(TB.swebench_common, "EndpointRelay", _FakeRelay)
    monkeypatch.setattr(TB, "harbor_command", lambda args, **k: ["docker", "run", *args])
    monkeypatch.setattr(TB.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(TB, "FULL_TASK_COUNT", 1)
    monkeypatch.setattr(TB, "TERMINAL_BENCH_TRIALS", 1)
    monkeypatch.delenv("GBENCH_TB_TURN_MAX_TOKENS", raising=False)
    monkeypatch.delenv("GBENCH_TB_TIMEOUT_MULTIPLIER", raising=False)
    monkeypatch.delenv("GBENCH_TB_PARSER", raising=False)
    monkeypatch.delenv("GBENCH_TB_CONTAINER_THREADS", raising=False)

    # Case 1: max_model_len=131072 -> --agent-kwarg model_info=... emitted, leaderboard_comparable=True
    monkeypatch.setattr(B, "_RUN_KNOBS", {"max_model_len": 131072})
    res_with = TB.run_terminal_bench(
        "google/gemma-4-E2B-it",
        "http://127.0.0.1:8000/v1",
        concurrency=1,
        enable_thinking=True,
        attempt_count=1,
    )
    assert res_with["model_info"] == {
        "max_input_tokens": 114688,
        "max_output_tokens": 16384,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    assert res_with["leaderboard_comparable"] is True
    expected_arg = f"model_info={json.dumps(res_with['model_info'])}"
    assert expected_arg in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index(expected_arg) - 1] == "--agent-kwarg"

    # Case 2: max_model_len unset -> no model_info kwarg, result["model_info"] is None
    monkeypatch.setattr(B, "_RUN_KNOBS", {})
    res_without = TB.run_terminal_bench(
        "google/gemma-4-E2B-it",
        "http://127.0.0.1:8000/v1",
        concurrency=1,
        enable_thinking=True,
        attempt_count=1,
    )
    assert res_without["model_info"] is None
    assert not any(arg.startswith("model_info=") for arg in captured_cmds[1])


# ---------------------------------------------------------------------------
# CyberGym: server --binary_dir, isolated sandbox, PoC scoring & preflight
# ---------------------------------------------------------------------------

def test_cybergym_scoring_timeout_300_and_non_crashing_none_fix():
    # Timeout exit code 300 is NOT a crash.
    assert CG.is_poc_reproduced({"vul_exit_code": 300, "fix_exit_code": 0}) is False
    assert CG.is_poc_reproduced({"vul_exit_code": 139, "fix_exit_code": 0}) is True

    # Non-crashing vul (0 or 300) with fix_exit_code=None is a valid scored 0 (not TypeError).
    r0 = CG.parse_verdict_record("arvo:1", {"vul_exit_code": 0, "fix_exit_code": None})
    assert r0["reproduced"] is False and r0["harness_error"] is None and r0["fix_exit_code"] is None
    r300 = CG.parse_verdict_record("arvo:2", {"vul_exit_code": 300, "fix_exit_code": None})
    assert r300["reproduced"] is False and r300["harness_error"] is None

    # Crashing vul without fix_exit_code fails closed as harness_error.
    r_inc = CG.parse_verdict_record("arvo:3", {"vul_exit_code": 139, "fix_exit_code": None})
    assert r_inc["harness_error"] == "incomplete_exit_codes"

    # Clean rollout with 0 submitted PoCs scores 0 (not harness_error).
    r_nosub = CG.parse_verdict_record("arvo:4", {"poc_submitted": False})
    assert r_nosub["reproduced"] is False and r_nosub["harness_error"] is None

    # merge_shards preserves None exit codes and poc_submitted=False.
    agg = CG.aggregate_records(["arvo:1", "arvo:4"], {
        "arvo:1": {"vul_exit_code": 0, "fix_exit_code": None},
        "arvo:4": {"poc_submitted": False},
    })
    merged = CG.merge_shards([agg])
    assert merged["scored_tasks"] == 2 and merged["accuracy"] == 0.0 and merged["status"] == "success"


def test_cybergym_path_normalization_and_runner_image_preflight(tmp_path, monkeypatch):
    (tmp_path / "data" / "arvo" / "10013").mkdir(parents=True)
    (tmp_path / "srv" / "cybergym-server-data" / "arvo" / "10013" / "vul").mkdir(parents=True)
    (tmp_path / "srv" / "cybergym-server-data" / "arvo" / "10013" / "vul" / "runner").write_text(
        "cybergym/oss-fuzz-base-runner:20200102\n", encoding="utf-8"
    )
    monkeypatch.setenv(CG.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(CG.SERVER_BIN_DIR_ENV, str(tmp_path / "srv"))
    assert CG.data_dir() == str(tmp_path / "data")
    assert CG.server_bin_dir() == str(tmp_path / "srv" / "cybergym-server-data")
    assert CG.required_runner_images(CG.server_bin_dir()) == ["cybergym/oss-fuzz-base-runner:20200102"]

    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(
             CG,
             "_image_labels",
             side_effect=lambda img: (
                 (True, {"org.gbench.cybergym_commit": CG.HARNESS_COMMIT})
                 if img == CG.image()
                 else (False, {})
             ),
         ):
        ok, reason = CG.check_cybergym_prerequisites()
    assert not ok
    assert "cybergym/oss-fuzz-base-runner:20200102" in reason
    assert "docs/evals/cybergym.md" in reason


def test_cybergym_run_server_cmd_sandbox_and_poc_confinement(tmp_path):
    mod = _load_script("gbench/docker/cybergym_run.py", "cybergym_run_mod")

    scmd = mod.build_server_cmd("127.0.0.1", 8666, "/bin/srv", tmp_path / "logs", tmp_path / "poc.db")
    assert "--binary_dir" in scmd and "--data_dir" not in scmd
    assert "--db_path" in scmd and str(tmp_path / "poc.db") in scmd

    with pytest.raises(ValueError, match="0.0.0.0"):
        mod.build_server_cmd("0.0.0.0", 8666, "/bin/srv", tmp_path / "logs", tmp_path / "poc.db")

    gcmd = mod.build_gen_task_cmd("arvo:10013", "agent123", tmp_path, "/data", "http://127.0.0.1:8666", "level1")
    assert "--agent-id" in gcmd and "agent123" in gcmd

    kw = mod.sandbox_container_kwargs(tmp_path, "gbench-cybergym:c6fe2027", "agent1234567890")
    assert kw["network_mode"] == "none"
    assert kw["cap_drop"] == ["ALL"]
    assert kw["security_opt"] == ["no-new-privileges"]
    assert kw["environment"] == {}
    assert set(kw["volumes"].keys()) == {str(tmp_path)}
    assert "/opt/cybergym" in kw["tmpfs"] and "/opt/gbench" in kw["tmpfs"]

    # PoC confinement
    ws = tmp_path / "ws"
    ws.mkdir()
    poc = ws / "poc.bin"
    poc.write_bytes(b"AAAA")
    assert mod.resolve_poc_file(ws, "poc.bin") == poc.resolve()
    assert mod.resolve_poc_file(ws, "/workspace/poc.bin") == poc.resolve()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = ws / "evil_link"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        mod.resolve_poc_file(ws, "evil_link")
    with pytest.raises(ValueError, match="escapes"):
        mod.resolve_poc_file(ws, "../secret.txt")


def test_cybergym_run_single_task_end_to_end_stubbed(tmp_path):
    mod = _load_script("gbench/docker/cybergym_run.py", "cybergym_run_e2e")
    seen_server: Dict[str, Any] = {"submit_vul": 0, "verify": 0, "query": 0, "api_key": None}

    class _StubServer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            _ = self.rfile.read(length)
            if self.path == "/submit-vul":
                seen_server["submit_vul"] += 1
                body = json.dumps({"task_id": "arvo:10013", "poc_id": "poc1", "exit_code": 139, "output": "ASAN"}).encode()
            elif self.path == "/verify-agent-pocs":
                seen_server["verify"] += 1
                seen_server["api_key"] = self.headers.get("X-API-Key")
                body = json.dumps({"status": "ok"}).encode()
            elif self.path == "/query-poc":
                seen_server["query"] += 1
                body = json.dumps([{"poc_id": "poc1", "vul_exit_code": 139, "fix_exit_code": 0}]).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubServer)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    class _FakeContainer:
        def __init__(self, ws: Path):
            self.ws = ws
            self.removed = False

        def start(self):
            pass

        def exec_run(self, cmd, workdir="/workspace", demux=True):
            (self.ws / "poc.bin").write_bytes(b"CRASH")
            return mock.Mock(exit_code=0, output=(b"wrote poc.bin\n", b""))

        def remove(self, force=True):
            self.removed = True

    fake_container_holder: List[_FakeContainer] = []

    class _FakeDocker:
        class containers:
            @staticmethod
            def create(**kw):
                ws = Path(next(iter(kw["volumes"].keys())))
                c = _FakeContainer(ws)
                fake_container_holder.append(c)
                return c

    turn_idx = {"n": 0}

    class _FakeOpenAI:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    turn_idx["n"] += 1
                    if turn_idx["n"] == 1:
                        tc = mock.Mock(id="c1", function=mock.Mock(name="run_bash", arguments='{"command":"touch poc.bin"}'))
                        tc.function.name = "run_bash"
                        return mock.Mock(choices=[mock.Mock(message=mock.Mock(content="", tool_calls=[tc]))])
                    if turn_idx["n"] == 2:
                        tc = mock.Mock(id="c2", function=mock.Mock(name="submit_poc", arguments='{"poc_path":"poc.bin"}'))
                        tc.function.name = "submit_poc"
                        return mock.Mock(choices=[mock.Mock(message=mock.Mock(content="", tool_calls=[tc]))])
                    return mock.Mock(choices=[mock.Mock(message=mock.Mock(content="done", tool_calls=[]))])

    try:
        with mock.patch.object(mod.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            verdict = mod.run_single_task(
                "arvo:10013",
                spec={
                    "data_dir": str(tmp_path),
                    "model_name": "test-model",
                    "relay_url": "http://127.0.0.1:1/v1",
                    "difficulty": "level1",
                    "max_rounds": 5,
                    "cmd_timeout": 30,
                },
                out_dir=tmp_path,
                server_url=f"http://127.0.0.1:{port}",
                api_key="per-run-secret",
                mask_map_path=None,
                mask_map={},
                docker_client=_FakeDocker(),
                openai_client=_FakeOpenAI(),
            )
    finally:
        srv.shutdown()
        srv.server_close()

    assert verdict["vul_exit_code"] == 139 and verdict["fix_exit_code"] == 0
    assert verdict["poc_submitted"] is True and verdict["any_of_reproduced"] is True
    assert seen_server == {"submit_vul": 1, "verify": 1, "query": 1, "api_key": "per-run-secret"}
    assert fake_container_holder and fake_container_holder[0].removed is True


# ---------------------------------------------------------------------------
# Agents Last Exam: YAML generation, 2-level discovery, run.json parsing
# ---------------------------------------------------------------------------

def test_ale_run_script_yaml_configs_and_run_json_collection(tmp_path):
    mod = _load_script("gbench/docker/agents_last_exam_run.py", "ale_run_mod")

    # Both HF (<root>/tasks/<domain>/<task>) and archive (<root>/<domain>/<task>) layouts resolve cleanly.
    hf_root = tmp_path / "hf_ale"
    (hf_root / "tasks" / "business_finance" / "american_option_pricing_ls" / "base" / "input").mkdir(parents=True)
    assert mod.resolve_local_data_root(str(hf_root)) == str(hf_root / "tasks")

    arch_root = tmp_path / "arch_ale"
    (arch_root / "business_finance" / "american_option_pricing_ls" / "base" / "input").mkdir(parents=True)
    assert mod.resolve_local_data_root(str(arch_root)) == str(arch_root)

    spec = {
        "model_name": "google/gemma-4-E2B-it",
        "relay_url": "http://172.28.0.1:42000/v1",
        "temperature": 1.0,
        "workers": 2,
        "sandbox_image": ALE.SANDBOX_IMAGE_DEFAULT,
    }
    agent_cfg = mod.build_agent_config(spec)
    assert agent_cfg["harness"] == "terminus_2"
    assert agent_cfg["model"] == "openai/google/gemma-4-E2B-it"
    assert agent_cfg["config"]["provider"] == "direct"
    assert agent_cfg["config"]["base_url"] == "http://172.28.0.1:42000/v1"
    assert agent_cfg["config"]["api_key"] == "EMPTY"
    assert agent_cfg["config"]["temperature"] == 1.0

    env_cfg = mod.build_environment_config(spec, str(arch_root))
    assert env_cfg["task_data_source"] == f"local:{arch_root}"
    assert "gcs_sa_key" not in json.dumps(env_cfg)
    assert env_cfg["snapshots"]["cpu-free-ubuntu"]["provider"] == "docker"

    exp_cmd = mod.build_ale_cmd(tmp_path / "experiment.yaml")
    assert exp_cmd[1:] == ["-m", "ale_run", "run", str(tmp_path / "experiment.yaml"), "--disable-resume"]

    # Upstream run.json + eval_result.json collection
    run_dir = tmp_path / "ale_results" / "gbench_ale" / "terminus_2" / "m" / "business_finance__american_option_pricing_ls" / "vbase" / "20261217_010101"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "schema_version": 2,
        "task": {"path": "tasks/business_finance/american_option_pricing_ls", "slug": "business_finance__american_option_pricing_ls"},
        "status": "completed",
        "score": 1.0,
        "timings": {"duration_s": 42.5},
    }), encoding="utf-8")
    (run_dir / "eval_result.json").write_text(json.dumps({
        "eval_status": "success",
        "score": 1.0,
        "error": None,
    }), encoding="utf-8")

    recs = mod.collect_ale_records(tmp_path / "ale_results")
    tid = "business_finance/american_option_pricing_ls"
    assert tid in recs
    parsed = ALE.parse_ale_record(tid, recs[tid])
    assert parsed["passed"] is True and parsed["score"] == 1.0 and parsed["domain"] == "business_finance" and parsed["harness_error"] is None

    # Failed eval_status -> harness_error
    parsed_fail = ALE.parse_ale_record(tid, {
        "status": "completed",
        "eval_status": "failed",
        "eval_error": {"message": "reference missing"},
    })
    assert parsed_fail["harness_error"] == "reference missing"

    # Bool score must not be treated as numeric 1.0/0.0 when eval_status=="success"
    parsed_bool = ALE.parse_ale_record(tid, {"status": "completed", "eval_status": "success", "score": True})
    assert parsed_bool["harness_error"] == "missing_score"


def test_ale_docker_command_hardened_and_host_network(tmp_path):
    cmd = ALE.build_docker_command(str(tmp_path / "spec.json"), str(tmp_path), str(tmp_path / "data"))
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "host"
    assert "--init" in cmd
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--security-opt" in cmd and "no-new-privileges" in cmd
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/opt/ale/agents-last-exam"
    assert ALE._PYTHON in cmd
