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

"""Offline unit tests for the native speculative decoding and MTP benchmark."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gbench.analysis.perf_method import parse_metrics, specdec_metrics_from_deltas
from gbench.core.config import BenchmarkConfig
from gbench.core.models import ModelConfig
from gbench.runners.specdec import (
    SpecDecBenchmarkRunner,
    build_vllm_speculative_config,
    load_specdec_dataset,
)
from gbench.web.cli_contract import build_argv, validate_job_spec
from gbench.web.schemas import JobSpec


def test_build_vllm_speculative_config_all_algorithms():
    assert build_vllm_speculative_config(None) is None
    assert build_vllm_speculative_config("mtp", draft_length=3) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    assert build_vllm_speculative_config("mtp", draft_model="org/mtp", draft_length=2) == {
        "method": "mtp",
        "num_speculative_tokens": 2,
        "model": "org/mtp",
    }
    assert build_vllm_speculative_config("eagle3", draft_model="org/eagle3", draft_length=4) == {
        "method": "eagle3",
        "num_speculative_tokens": 4,
        "model": "org/eagle3",
    }
    assert build_vllm_speculative_config("ngram", draft_length=5) == {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    }

    with pytest.raises(ValueError, match="--draft-model is required"):
        build_vllm_speculative_config("eagle", draft_model=None, draft_length=3)
    with pytest.raises(ValueError, match="--draft-length"):
        build_vllm_speculative_config("mtp", draft_length=0)
    with pytest.raises(ValueError, match="Unsupported --specdec-algorithm"):
        build_vllm_speculative_config("unknown_alg", draft_length=3)


def test_parse_metrics_and_specdec_deltas_math():
    before_text = """
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{model_name="m"} 10
vllm:spec_decode_num_draft_tokens_total{model_name="m"} 30
vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 15
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="0"} 8
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="1"} 5
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="2"} 2
"""
    after_text = """
vllm:spec_decode_num_drafts_total{model_name="m"} 110
vllm:spec_decode_num_draft_tokens_total{model_name="m"} 330
vllm:spec_decode_num_accepted_tokens_total{model_name="m"} 215
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="0"} 98
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="1"} 75
vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name="m",position="2"} 42
"""
    before = parse_metrics(before_text)
    after = parse_metrics(after_text)
    res = specdec_metrics_from_deltas(before, after)

    assert res["num_drafts"] == 100.0
    assert res["num_draft_tokens"] == 300.0
    assert res["num_accepted_tokens"] == 200.0
    assert res["mean_accepted_draft_tokens"] == 2.0
    assert res["mean_acceptance_length"] == 3.0
    assert res["draft_acceptance_rate_pct"] == pytest.approx(66.667, abs=1e-3)
    assert res["per_pos_accepted"] == {"0": 90.0, "1": 70.0, "2": 40.0}
    assert res["per_pos_acceptance_rate_pct"] == {"0": 90.0, "1": 70.0, "2": 40.0}
    assert res["per_pos_sum_matches_total"] is True

    # Negative delta (server restart) must yield None rather than negative tau.
    reset_res = specdec_metrics_from_deltas(after, before)
    assert reset_res["mean_acceptance_length"] is None
    assert reset_res["draft_acceptance_rate_pct"] is None


def test_load_specdec_dataset_random_and_local_speed(tmp_path):
    rand_items = load_specdec_dataset("random", random_isl=128, limit=5)
    assert len(rand_items) == 5
    assert all(len(it.turns) == 1 for it in rand_items)
    assert rand_items[0].turns[0] != rand_items[1].turns[0]

    # Local parquet SPEED-Bench split
    split_dir = tmp_path / "qualitative"
    split_dir.mkdir()
    table = pa.table({
        "question_id": ["q1", "q2"],
        "category": ["coding", "math"],
        "turns": [["Write quicksort.", "Analyze complexity."], ["Solve x^2=4."]],
    })
    pq.write_table(table, split_dir / "test.parquet")
    items = load_specdec_dataset("speed", dataset_path=str(tmp_path), speed_split="qualitative")
    assert len(items) == 2
    assert items[0].category == "coding"
    assert len(items[0].turns) == 2

    # Unresolved TURNS_PLACEHOLDER must fail closed.
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        json.dumps({"question_id": "bad1", "category": "coding", "turns": ["TURNS_PLACEHOLDER"]})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="TURNS_PLACEHOLDER"):
        load_specdec_dataset("speed", dataset_path=str(bad_file), speed_split="qualitative")


def test_specdec_runner_end_to_end_against_stub_server(tmp_path):
    state = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "p0": 0, "p1": 0, "p2": 0}
    lock = threading.Lock()

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "stub-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                with lock:
                    p = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
                    lines = [
                        f'vllm:spec_decode_num_drafts_total{{m="s"}} {state["drafts"]}',
                        f'vllm:spec_decode_num_draft_tokens_total{{m="s"}} {state["draft_tokens"]}',
                        f'vllm:spec_decode_num_accepted_tokens_total{{m="s"}} {state["accepted"]}',
                        f'{p}{{position="0"}} {state["p0"]}',
                        f'{p}{{position="1"}} {state["p1"]}',
                        f'{p}{{position="2"}} {state["p2"]}',
                    ]
                    text = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                state["drafts"] += 10
                state["draft_tokens"] += 30
                state["accepted"] += 18
                state["p0"] += 9
                state["p1"] += 6
                state["p2"] += 3

            chunks = [
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 16}},
            ]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            raw = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        ds_file = tmp_path / "mt.jsonl"
        ds_file.write_text(
            "\n".join([
                json.dumps({"prompt_id": "1", "category": "coding", "prompt": ["Turn 1", "Turn 2"]}),
                json.dumps({"prompt_id": "2", "category": "math", "prompt": ["Solve 2+2"]}),
            ]) + "\n",
            encoding="utf-8",
        )
        cfg = BenchmarkConfig(
            remote_endpoint=f"http://127.0.0.1:{port}/v1",
            results_dir=str(tmp_path / "out"),
            specdec=True,
            specdec_algorithm="mtp",
            specdec_draft_length=3,
            specdec_dataset="mtbench",
            specdec_dataset_path=str(ds_file),
            specdec_concurrency=2,
            specdec_warmup=1,
            specdec_max_output_tokens=64,
        )
        model = ModelConfig(name="stub-model", short_name="stub-model", hf_model_id="stub-model")
        res = SpecDecBenchmarkRunner(cfg).run(model)

        assert res["benchmark_type"] == "specdec"
        assert res["failed"] is False
        assert res["metrics_available"] is True
        assert res["num_conversations"] == 2
        assert res["overall"]["num_turns"] == 3
        assert res["overall"]["total_output_tokens"] == 48
        assert res["overall"]["mean_acceptance_length"] == pytest.approx(2.8, abs=1e-3)
        assert res["overall"]["draft_acceptance_rate_pct"] == pytest.approx(60.0, abs=1e-3)
        assert res["overall"]["per_pos_sum_matches_total"] is True
        assert set(res["per_category"]) == {"coding", "math"}
        assert (tmp_path / "out" / "specdec_stub-model.json").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_web_specdec_schema_argv_and_validation():
    spec = JobSpec(
        mode="specdec",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        specdec_algorithm="mtp",
        draft_length=3,
        specdec_dataset="mtbench",
        specdec_concurrency=4,
        specdec_verify_golden=True,
    )
    argv = build_argv(spec)
    assert "--specdec-only" in argv
    assert "--specdec-algorithm=mtp" in argv
    assert "--draft-length" in argv and argv[argv.index("--draft-length") + 1] == "3"
    assert "--specdec-concurrency" in argv and argv[argv.index("--specdec-concurrency") + 1] == "4"
    assert "--specdec-verify-golden" in argv
    assert validate_job_spec(spec) == []

    bad_spec = JobSpec(
        mode="specdec",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        specdec_algorithm="eagle3",
        draft_length=3,
    )
    errs = validate_job_spec(bad_spec)
    assert any("--draft-model is required" in e for e in errs)


def test_compute_specdec_speedup():
    from gbench.runners.specdec import compute_specdec_speedup

    sp = compute_specdec_speedup(
        {"output_tok_s": 100.0, "tpot_p50_ms": 10.0, "e2e_p50_ms": 2000.0, "ttft_p50_ms": 40.0},
        {"output_tok_s": 180.0, "tpot_p50_ms": 5.0, "e2e_p50_ms": 1000.0, "ttft_p50_ms": 44.0},
    )
    assert sp["output_tok_s_speedup"] == 1.8
    assert sp["tpot_p50_speedup"] == 2.0
    assert sp["e2e_p50_speedup"] == 2.0
    assert sp["ttft_p50_ratio"] == 1.1


def test_paired_managed_baseline_and_specdec_run(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig
    from gbench.runners.specdec import SpecDecBenchmarkRunner

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    seen_cfgs = []

    def fake_start(model_cfg, spec_cfg):
        seen_cfgs.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        is_base = len(seen_cfgs) == 1
        return {
            "overall": {
                "output_tok_s": 100.0 if is_base else 175.0,
                "tpot_p50_ms": 10.0 if is_base else 5.5,
                "e2e_p50_ms": 2000.0 if is_base else 1100.0,
                "ttft_p50_ms": 40.0,
                "mean_acceptance_length": None if is_base else 2.2,
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": not is_base,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert len(seen_cfgs) == 2
    assert seen_cfgs[0] is None
    assert seen_cfgs[1] == {
        "method": "mtp",
        "num_speculative_tokens": 4,
        "model": "test/m-assistant",
    }
    assert res["specdec_config"]["paired_baseline"] is True
    assert res["baseline"]["overall"]["output_tok_s"] == 100.0
    assert res["speedup"]["output_tok_s_speedup"] == 1.75


def test_multi_gamma_and_multi_concurrency_sweep(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from gbench.core.config import BenchmarkConfig
    from gbench.core.models import ModelConfig
    from gbench.runners.specdec import SpecDecBenchmarkRunner

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1, 4],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    launches = []

    def fake_start(model_cfg, spec_cfg):
        launches.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        conc = kw["concurrency"]
        cur = launches[-1]
        gamma = 0 if cur is None else cur["num_speculative_tokens"]
        tok_s = 100.0 * conc * (1.0 if gamma == 0 else (1.8 if gamma == 4 else 1.9))
        return {
            "overall": {
                "output_tok_s": tok_s,
                "tpot_p50_ms": 10.0 / (1.0 if gamma == 0 else 1.8),
                "e2e_p50_ms": 1000.0 / (1.0 if gamma == 0 else 1.8),
                "ttft_p50_ms": 30.0,
                "mean_acceptance_length": None if gamma == 0 else (2.5 if gamma == 4 else 2.7),
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": gamma > 0,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    # 1 baseline server + 2 gamma servers (4 and 5), reusing each across concurrencies [1, 4]
    assert len(launches) == 3
    assert launches[0] is None
    assert launches[1]["num_speculative_tokens"] == 4
    assert launches[2]["num_speculative_tokens"] == 5
    assert len(res["runs"]) == 4
    pairs = [(r["draft_length"], r["concurrency"]) for r in res["runs"]]
    assert pairs == [(4, 1), (4, 4), (5, 1), (5, 4)]
    assert res["runs"][0]["speedup"]["output_tok_s_speedup"] == 1.8
    assert res["runs"][2]["speedup"]["output_tok_s_speedup"] == 1.9


def test_resolve_specdec_algorithm_from_vllm_and_strict_fallback(monkeypatch):
    import sys
    import types
    from gbench.runners.specdec import resolve_specdec_algorithm_from_vllm

    def _install_fake_vllm(detected_method):
        fake_model_mod = types.ModuleType("vllm.config.model")
        fake_parallel_mod = types.ModuleType("vllm.config.parallel")
        fake_spec_mod = types.ModuleType("vllm.config.speculative")

        class FakeMC:
            def __init__(self, **kw):
                self.kw = kw

        class FakePC:
            def __init__(self, **kw):
                self.kw = kw

        class FakeSC:
            def __init__(self, **kw):
                self.kw = kw
                self.method = detected_method

        fake_model_mod.ModelConfig = FakeMC
        fake_parallel_mod.ParallelConfig = FakePC
        fake_spec_mod.SpeculativeConfig = FakeSC
        monkeypatch.setitem(sys.modules, "vllm.config.model", fake_model_mod)
        monkeypatch.setitem(sys.modules, "vllm.config.parallel", fake_parallel_mod)
        monkeypatch.setitem(sys.modules, "vllm.config.speculative", fake_spec_mod)

    _install_fake_vllm("mtp")
    assert resolve_specdec_algorithm_from_vllm("org/target", "org/assistant", draft_length=4) == "mtp"

    _install_fake_vllm("draft_model")
    with pytest.raises(ValueError, match="did not match draft model"):
        resolve_specdec_algorithm_from_vllm("org/target", "org/unrecognized", draft_length=4)

    _install_fake_vllm(None)
    with pytest.raises(ValueError, match="did not match draft model"):
        resolve_specdec_algorithm_from_vllm("org/target", "org/unrecognized", draft_length=4)


def test_specdec_runner_autodetects_algorithm_without_flag(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_draft_model="test/m-assistant",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    launches = []

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_specdec_algorithm_from_vllm",
        lambda **kw: "mtp",
    )

    def fake_start(model_cfg, spec_cfg):
        launches.append(spec_cfg)
        return MagicMock(), "http://127.0.0.1:8000/v1", 8000

    async def fake_exec(base_url, model_id, items, **kw):
        cur = launches[-1]
        gamma = 0 if cur is None else cur["num_speculative_tokens"]
        return {
            "overall": {
                "output_tok_s": 100.0 if gamma == 0 else 185.0,
                "tpot_p50_ms": 10.0 if gamma == 0 else 5.4,
                "e2e_p50_ms": 1000.0 if gamma == 0 else 540.0,
                "ttft_p50_ms": 30.0,
                "mean_acceptance_length": None if gamma == 0 else 2.6,
            },
            "per_category": {},
            "num_conversations": len(items),
            "metrics_available": gamma > 0,
        }

    monkeypatch.setattr(runner, "_start_managed_vllm_server", fake_start)
    monkeypatch.setattr(runner, "_stop_managed_server", lambda p: None)
    monkeypatch.setattr(runner, "_execute_workload", fake_exec)
    monkeypatch.setattr(
        "gbench.runners.specdec._endpoint.resolve_served_model",
        lambda *a, **k: "test/m",
    )

    res = runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert res["specdec_config"]["algorithm"] == "mtp"
    assert res["specdec_config"]["draft_lengths"] == [4, 5]
    assert len(launches) == 3
    assert launches[0] is None
    assert launches[1] == {"method": "mtp", "num_speculative_tokens": 4, "model": "test/m-assistant"}
    assert launches[2] == {"method": "mtp", "num_speculative_tokens": 5, "model": "test/m-assistant"}


def test_specdec_runner_cancels_before_server_launch_on_unmatched_draft(monkeypatch, tmp_path):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm=None,
        specdec_draft_model="test/unknown-draft",
        specdec_draft_length=4,
        specdec_draft_lengths=[4, 5],
        specdec_concurrency=1,
        specdec_concurrencies=[1],
        specdec_dataset="random",
        specdec_limit=2,
        specdec_warmup=0,
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    started = []

    def fail_detect(**kw):
        raise ValueError("vLLM did not match draft model")

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_specdec_algorithm_from_vllm",
        fail_detect,
    )
    monkeypatch.setattr(
        runner,
        "_start_managed_vllm_server",
        lambda *a, **k: started.append(True),
    )

    with pytest.raises(ValueError, match="did not match draft model"):
        runner.run(ModelConfig(name="m", short_name="m", hf_model_id="test/m"))
    assert started == []


def test_specdec_start_server_port_error_tp_size_and_list_serve_args(monkeypatch, tmp_path):
    cfg = BenchmarkConfig(
        specdec=True,
        specdec_only=True,
        specdec_algorithm="mtp",
        specdec_draft_model="org/draft",
        specdec_tp_size=None,
        tensor_parallel_size=4,
        num_gpus=1,
        vllm_serve_args=["--enforce-eager", "--enable-prefix-caching"],
        results_dir=str(tmp_path),
    )
    runner = SpecDecBenchmarkRunner(cfg)
    model = ModelConfig(name="m", short_name="m", hf_model_id="test/m")

    # Bug #9: resolve_server_port returning (None, reason) must raise RuntimeError(reason).
    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_server_port",
        lambda: (None, "port 8000 already in use"),
    )
    with pytest.raises(RuntimeError, match="port 8000 already in use"):
        runner._start_managed_vllm_server(model, None)

    # Bugs #4 & #7: tensor_parallel_size and list[str] vllm_serve_args must be forwarded cleanly.
    captured = {}

    class _FakeProc:
        def poll(self):
            return None

    class _FakeResp:
        status_code = 200

    monkeypatch.setattr(
        "gbench.runners.specdec.resolve_server_port",
        lambda: (18123, "auto"),
    )
    monkeypatch.setattr(
        "gbench.runners.specdec.subprocess.Popen",
        lambda cmd, **kw: captured.setdefault("cmd", list(cmd)) and _FakeProc(),
    )
    monkeypatch.setattr(
        "gbench.runners.specdec.requests.get",
        lambda *a, **kw: _FakeResp(),
    )
    proc, base_url, port = runner._start_managed_vllm_server(model, None)
    assert port == 18123
    assert base_url == "http://127.0.0.1:18123/v1"
    cmd = captured["cmd"]
    tp_idx = cmd.index("--tensor-parallel-size")
    assert cmd[tp_idx + 1] == "4"
    assert "--enforce-eager" in cmd
    assert "--enable-prefix-caching" in cmd
    proc._gbench_log_fh.close()

