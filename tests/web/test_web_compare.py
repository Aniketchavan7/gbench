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

"""Regression tests for multi-pillar and multi-suite run comparisons."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

from gbench.core.config import GpuInfo
from gbench.web.app import create_app
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.queue_manager import QueueManager


def _write_run(
    root: Path,
    run_id: str,
    *,
    commit: str = "sha-1",
    conditions: Optional[List[Dict[str, Any]]] = None,
    models: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {
        "timestamp": run_id,
        "host": "node-1",
        "models": ["google/gemma-4-E4B-it"],
        "gbench": {"commit": commit},
    }
    if conditions is not None:
        meta["conditions"] = conditions
    (rdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (rdir / "summary.json").write_text(
        json.dumps({"timestamp": run_id, "models": models or []}),
        encoding="utf-8",
    )
    return rdir


def _cond(
    pillar: str,
    scaffold_id: str,
    *,
    model: str = "google/gemma-4-E4B-it",
    fmt: str = "hf",
    pinned: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "pillar": pillar,
        "model": model,
        "format": fmt,
        "scaffold": {"scaffold_id": scaffold_id, "pinned": pinned or {}},
    }


def _eval_rec(
    eval_name: str,
    *,
    thinking: bool = False,
    scaffold_id: str = "sc_eval_1",
    run_shape: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "benchmark_type": "eval",
        "eval_name": eval_name,
        "model_name": "google/gemma-4-E4B-it",
        "format": "hf",
        "thinking": thinking,
        "scaffold_id": scaffold_id,
        "run_shape": run_shape or {"temperature": 1.0 if thinking else 0.0},
    }


def test_identical_multi_pillar_runs_are_comparable(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [
        _cond("serving", "sc_serv_1", pinned={"load_shape": {"batch": [1]}}),
        _cond("evals", "sc_eval_1", pinned={"decode": {"temperature": 0.0}}),
    ]
    _write_run(
        res_dir, "04-12-010000", conditions=conds, models=[_eval_rec("mmlu")]
    )
    _write_run(
        res_dir, "04-12-020000", conditions=conds, models=[_eval_rec("mmlu")]
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []
    assert res["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
    assert res["scaffold_diffs"] == []


def test_genuine_scaffold_mismatch_reports_changed_fields(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    base_pinned = {
        "decode": {"temperature": 0.0},
        "prompt_version": {"thinking": False},
        "scoring_version": {"judge": "gemini"},
        "serving_environment": {"tp": 1},
        "load_shape": {"concurrency": 32},
    }
    cand_pinned = {
        **base_pinned,
        "decode": {"temperature": 0.7},
        "load_shape": {"concurrency": 16},
    }
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_1", pinned=base_pinned),
        ],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_2", pinned=cand_pinned),
        ],
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is False
    assert {"scaffold_id", "decode", "load_shape"} <= set(res["divergences"])
    assert len(res["scaffold_diffs"]) == 1
    diff = res["scaffold_diffs"][0]
    assert diff["pillar"] == "evals"
    assert diff["scaffold_ids"] == {
        "04-12-010000": "sc_eval_1",
        "04-12-020000": "sc_eval_2",
    }
    assert diff["fields"]["decode"] == {
        "baseline": {"temperature": 0.0},
        "candidate": {"temperature": 0.7},
    }
    assert diff["fields"]["load_shape"] == {
        "baseline": {"concurrency": 32},
        "candidate": {"concurrency": 16},
    }


def test_multiple_suites_with_different_run_shapes_do_not_diverge(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("evals", "sc_eval_1")]
    recs_a = [
        _eval_rec(
            "mmlu",
            thinking=False,
            run_shape={"temperature": 0.0, "max_output_tokens": 16384},
        ),
        _eval_rec(
            "gpqa",
            thinking=True,
            run_shape={"temperature": 1.0, "max_output_tokens": 65536},
        ),
        {
            "benchmark_type": "serving",
            "model_name": "google/gemma-4-E4B-it",
            "format": "hf",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]
    recs_b = list(reversed(recs_a))
    _write_run(res_dir, "04-12-010000", conditions=conds, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []


def test_genuine_run_shape_mismatch_is_detected(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("evals", "sc_eval_1")]
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=conds,
        models=[
            _eval_rec("mmlu", run_shape={"temperature": 0.0}),
            _eval_rec("gpqa", thinking=True, run_shape={"temperature": 1.0}),
        ],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=conds,
        models=[
            _eval_rec("mmlu", run_shape={"temperature": 0.0}),
            _eval_rec("gpqa", thinking=True, run_shape={"temperature": 0.6}),
        ],
    )

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is False
    assert res["divergences"] == ["temperature"]


def test_missing_records_and_unrelated_shared_scaffolds(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)

    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("serving", "sc_serv_1"),
            _cond("evals", "sc_eval_1"),
        ],
        models=[_eval_rec("mmlu"), _eval_rec("gpqa")],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[_cond("serving", "sc_serv_1")],
        models=[_eval_rec("mmlu")],
    )
    res_missing = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_missing["comparable"] is False
    assert {"missing_condition", "missing_record"} <= set(
        res_missing["divergences"]
    )

    _write_run(
        res_dir,
        "04-12-030000",
        conditions=[_cond("evals", "sc_shared", model="org/model-a")],
    )
    _write_run(
        res_dir,
        "04-12-040000",
        conditions=[_cond("serving", "sc_shared", model="org/model-b")],
    )
    res_unrelated = mgr.compare_runs(["04-12-030000", "04-12-040000"])
    assert res_unrelated["comparable"] is False
    assert "missing_condition" in res_unrelated["divergences"]


def test_existing_response_compatibility_via_api(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "app.db")
    gcs = GcsSyncManager(results_dir=results_dir, db=db)
    qm = QueueManager(
        db=db,
        results_dir=results_dir,
        gpu_provider=lambda: [GpuInfo(0, "GPU-0", 80.0, 79.0, ())],
        port_checker=lambda _p: True,
        process_cmd_prefix=["python", "-c", "print('ok')"],
        gcs_sync=gcs,
    )
    app = create_app(
        results_dir=results_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=gcs,
        auth_token="bootstrap-secret-token-1234567890",
    )

    conds = [_cond("serving", "sc_serv_1"), _cond("evals", "sc_eval_1")]
    _write_run(
        results_dir,
        "04-12-100000",
        conditions=conds,
        models=[_eval_rec("mmlu")],
    )
    _write_run(
        results_dir,
        "04-12-110000",
        conditions=conds,
        models=[_eval_rec("mmlu")],
    )

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }
    with client:
        r = client.get(
            "/api/runs/compare?run_ids=04-12-100000,04-12-110000",
            headers=headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert isinstance(body["runs"], list) and len(body["runs"]) == 2
        assert body["comparable"] is True
        assert body["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
        assert body["divergences"] == []


def test_cross_model_comparison_with_identical_scaffolds_is_comparable(
    tmp_path,
):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    model_a = "google/gemma-4-E4B-it"
    model_b = "google/gemma-4-26B-A4B-it"

    conds_a = [
        _cond(
            "serving",
            "sc_serv_1",
            model=model_a,
            fmt="hf",
            pinned={"load_shape": {"batch_sizes": [1, 32]}},
        ),
        _cond(
            "evals",
            "sc_eval_1",
            model=model_a,
            fmt="hf",
            pinned={"decode": {"temperature": 0.0}},
        ),
    ]
    conds_b = [
        _cond(
            "serving",
            "sc_serv_1",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"load_shape": {"batch_sizes": [1, 32]}},
        ),
        _cond(
            "evals",
            "sc_eval_1",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"decode": {"temperature": 0.0}},
        ),
    ]
    recs_a = [
        {
            **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
            "model_name": model_a,
            "format": "hf",
        },
        {
            "benchmark_type": "serving",
            "model_name": model_a,
            "format": "hf",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]
    recs_b = [
        {
            **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
            "model_name": model_b,
            "format": "remote-endpoint",
        },
        {
            "benchmark_type": "serving",
            "model_name": model_b,
            "format": "remote-endpoint",
            "campaign": "chat-like",
            "multimodal": False,
            "batch_size": 32,
            "run_shape": {"batch_size": 32},
        },
    ]

    _write_run(res_dir, "04-12-010000", conditions=conds_a, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds_b, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []
    assert res["scaffold_ids"] == ["sc_eval_1", "sc_serv_1"]
    assert res["scaffold_diffs"] == []

    # Genuine config difference between models must still be detected
    conds_b_diff = [
        conds_b[0],
        _cond(
            "evals",
            "sc_eval_2",
            model=model_b,
            fmt="remote-endpoint",
            pinned={"decode": {"temperature": 0.7}},
        ),
    ]
    _write_run(
        res_dir, "04-12-030000", conditions=conds_b_diff, models=recs_b
    )
    res_diff = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_diff["comparable"] is False
    assert {"scaffold_id", "decode"} <= set(res_diff["divergences"])
    assert res_diff["scaffold_diffs"][0]["pillar"] == "evals"
    assert res_diff["scaffold_diffs"][0]["fields"]["decode"] == {
        "baseline": {"temperature": 0.0},
        "candidate": {"temperature": 0.7},
    }


def test_cross_model_evals_ignores_served_model_id_in_run_shape(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds_a = [_cond("evals", "sc_eval_1", model="google/gemma-4-E4B-it")]
    conds_b = [_cond("evals", "sc_eval_1", model="google/gemma-4-26B-A4B-it")]
    recs_a = [
        _eval_rec(
            "mmlu",
            run_shape={
                "temperature": 0.0,
                "max_output_tokens": 16384,
                "served_model_id": "google/gemma-4-E4B-it",
            },
        )
    ]
    recs_b = [
        {
            **_eval_rec(
                "mmlu",
                run_shape={
                    "temperature": 0.0,
                    "max_output_tokens": 16384,
                    "served_model_id": "google/gemma-4-26B-A4B-it",
                },
            ),
            "model_name": "google/gemma-4-26B-A4B-it",
        }
    ]
    _write_run(res_dir, "04-12-010000", conditions=conds_a, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds_b, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []

    # Other run_shape keys still trigger divergence on cross-model runs
    recs_b_diff = [
        {
            **recs_b[0],
            "run_shape": {
                **recs_b[0]["run_shape"],
                "max_output_tokens": 8192,
            },
        }
    ]
    _write_run(res_dir, "04-12-030000", conditions=conds_b, models=recs_b_diff)
    res_diff = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_diff["comparable"] is False
    assert "max_output_tokens" in res_diff["divergences"]


def test_throughput_sweeps_distinguish_lengths_with_na_batch_size(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    conds = [_cond("throughput", "sc_tp_1")]
    recs_a = [
        {
            "benchmark_type": "throughput",
            "model": "gemma-4-E4B-it",
            "batch_size": "N/A",
            "input_length": 128,
            "output_length": 128,
            "scaffold_id": "sc_tp_1",
        },
        {
            "benchmark_type": "throughput",
            "model": "gemma-4-E4B-it",
            "batch_size": "N/A",
            "input_length": 512,
            "output_length": 256,
            "scaffold_id": "sc_tp_1",
        },
        {
            "benchmark_type": "throughput_multimodal",
            "model": "gemma-4-E4B-it",
            "multimodal": True,
            "batch_size": "N/A",
            "input_length": 1152,
            "input_length_nominal": 128,
            "output_length": 128,
            "scaffold_id": "sc_tp_1",
        },
    ]
    recs_b = [
        {**recs_a[0], "model": "gemma-4-26B-A4B-it"},
        {**recs_a[1], "model": "gemma-4-26B-A4B-it"},
        {
            **recs_a[2],
            "model": "gemma-4-26B-A4B-it",
            "input_length": 1088,
        },
    ]
    _write_run(res_dir, "04-12-010000", conditions=conds, models=recs_a)
    _write_run(res_dir, "04-12-020000", conditions=conds, models=recs_b)

    res = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res["comparable"] is True
    assert res["divergences"] == []

    # Dropping one (input_length, output_length) point must not collide
    _write_run(
        res_dir,
        "04-12-030000",
        conditions=conds,
        models=[recs_b[0], recs_b[2]],
    )
    res_missing = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_missing["comparable"] is False
    assert "missing_record" in res_missing["divergences"]


def test_multi_model_single_run_preserves_all_conditions_and_records(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    m1 = "google/gemma-4-E4B-it"
    m2 = "google/gemma-4-26B-A4B-it"
    cond_1 = _cond("evals", "sc_eval_1", model=m1, fmt="hf")
    cond_2 = _cond("evals", "sc_eval_2", model=m2, fmt="hf")
    rec_1 = {
        **_eval_rec("mmlu", scaffold_id="sc_eval_1"),
        "model_name": m1,
    }
    rec_2 = {
        **_eval_rec("mmlu", scaffold_id="sc_eval_2"),
        "model_name": m2,
    }

    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[cond_1, cond_2],
        models=[rec_1, rec_2],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[cond_2, cond_1],
        models=[rec_2, rec_1],
    )
    res_ok = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert res_ok["comparable"] is True
    assert res_ok["divergences"] == []

    # Comparing a 2-model run vs a 1-model run must surface missing entries
    _write_run(res_dir, "04-12-030000", conditions=[cond_2], models=[rec_2])
    res_partial = mgr.compare_runs(["04-12-010000", "04-12-030000"])
    assert res_partial["comparable"] is False
    assert {"missing_condition", "missing_record"} <= set(
        res_partial["divergences"]
    )


def test_three_run_comparison_missing_run_and_ordering_symmetry(tmp_path):
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(results_dir=res_dir)
    cond_ok = [
        _cond("evals", "sc_eval_1", pinned={"decode": {"temperature": 0.0}})
    ]
    cond_diff = [
        _cond("evals", "sc_eval_2", pinned={"decode": {"temperature": 0.6}})
    ]
    rec_ok = [_eval_rec("mmlu", scaffold_id="sc_eval_1")]
    rec_diff = [_eval_rec("mmlu", scaffold_id="sc_eval_2")]

    _write_run(res_dir, "04-12-010000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-020000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-030000", conditions=cond_ok, models=rec_ok)
    _write_run(res_dir, "04-12-040000", conditions=cond_diff, models=rec_diff)

    res_three = mgr.compare_runs(
        ["04-12-010000", "04-12-020000", "04-12-030000"]
    )
    assert res_three["comparable"] is True
    assert res_three["divergences"] == []

    # Missing third run must invalidate comparability rather than drop silently
    res_missing_run = mgr.compare_runs(
        ["04-12-010000", "04-12-020000", "04-12-999999"]
    )
    assert res_missing_run["comparable"] is False
    assert "missing_run" in res_missing_run["divergences"]

    fwd = mgr.compare_runs(["04-12-010000", "04-12-020000", "04-12-040000"])
    rev = mgr.compare_runs(["04-12-040000", "04-12-020000", "04-12-010000"])
    assert fwd["comparable"] is False
    assert rev["comparable"] is False
    assert fwd["divergences"] == rev["divergences"]
    assert fwd["scaffold_diffs"][0]["scaffold_ids"] == {
        "04-12-010000": "sc_eval_1",
        "04-12-020000": "sc_eval_1",
        "04-12-040000": "sc_eval_2",
    }


def test_scaffold_diff_edge_cases_and_api_contract(tmp_path):
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "jobs.db")
    mgr = GcsSyncManager(results_dir=res_dir, db=db)
    qm = QueueManager(
        db=db,
        results_dir=res_dir,
        gpu_provider=lambda: [GpuInfo(0, "L4", 24.0, 24.0, ())],
        port_checker=lambda _p: True,
        process_cmd_prefix=["python", "-c", "print('ok')"],
        gcs_sync=mgr,
    )

    # Different scaffold_id with identical pinned fields vs same id w/ diff
    _write_run(
        res_dir,
        "04-12-010000",
        conditions=[
            _cond("evals", "sc_eval_1", pinned={"decode": {"temp": 0.0}}),
            _cond("golden", "sc_gold_a"),
        ],
        models=[_eval_rec("mmlu", scaffold_id="sc_eval_1")],
    )
    _write_run(
        res_dir,
        "04-12-020000",
        conditions=[
            _cond("evals", "sc_eval_1", pinned={"decode": {"temp": 0.5}}),
            _cond("golden", "sc_gold_b"),
        ],
        models=[_eval_rec("mmlu", scaffold_id="sc_eval_1")],
    )

    app = create_app(
        results_dir=res_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=mgr,
        auth_token="bootstrap-secret-token-1234567890",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    with client:
        resp = client.get(
            "/api/runs/compare?run_ids=04-12-010000,04-12-020000",
            headers={
                "Authorization": "Bearer bootstrap-secret-token-1234567890"
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["comparable"] is False
        assert {"scaffold_id", "decode"} <= set(body["divergences"])
        diffs = {d["pillar"]: d for d in body["scaffold_diffs"]}
        assert diffs["evals"]["fields"]["decode"] == {
            "baseline": {"temp": 0.0},
            "candidate": {"temp": 0.5},
        }
        assert diffs["golden"]["fields"] == {}
        assert diffs["golden"]["scaffold_ids"] == {
            "04-12-010000": "sc_gold_a",
            "04-12-020000": "sc_gold_b",
        }
