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

"""One shape for the summary.json records of every pillar.

A record keeps gBench's own field names and values (docs/results.md): nothing
is rescored here. Its config is the key gbench-web pairs records on, so two
records with the same config are the ones a comparison puts side by side.
"""

from __future__ import annotations

from typing import Any, Dict, List

from gbench.mcp_server.metrics import record_metrics, specdec_metrics
from gbench.web.gcs_sync import _is_failed_record, _record_key

#: The names of _record_key's positions, by the length of the key it returns.
_KEY_NAMES = {
    2: ("benchmark_type", "golden_track"),
    3: ("benchmark_type", "eval_name", "thinking"),
    4: ("benchmark_type", "campaign", "multimodal", "scenario"),
    6: (
        "benchmark_type",
        "campaign",
        "multimodal",
        "batch_size",
        "input_length",
        "output_length",
    ),
}

#: Copied as gBench wrote them, when the record has them: how far the result
#: can be trusted and what it may be compared with (docs/results.md).
_PROVENANCE_FIELDS = (
    "scaffold_id",
    "leaderboard_comparable",
    "leaderboard_comparable_reason",
    "repeatability_valid",
    "eval_limit",
    "served_model_id",
)
_MAX_REASON_CHARS = 1000


def record_config(rec: Dict[str, Any]) -> Dict[str, Any]:
    """What was measured, without who was: the fields records pair on."""
    key = _record_key(rec)
    names = _KEY_NAMES[len(key)]
    return {n: v for n, v in zip(names, key, strict=True) if v != ""}


def record_subject(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The model that was measured, as the record identifies it."""
    model = rec.get("model_name") or rec.get("model")
    out = {
        "model": model or rec.get("model_short"),
        "format": rec.get("format"),
        "subject_id": rec.get("subject_id"),
    }
    return {k: v for k, v in out.items() if v is not None}


def record_status(rec: Dict[str, Any], failed: bool = False) -> str:
    """gBench's status, or for the pillars that write none what it implies."""
    failed = failed or _is_failed_record(rec, set())
    return str(rec.get("status") or ("error" if failed else "completed"))


def summarize_record(
    rec: Dict[str, Any], failed: bool = False
) -> List[Dict[str, Any]]:
    """The record in the common shape. failed: it is one of the run's failures.

    A list, because a SpecDec record holds a sweep: one summary per entry.
    """
    failed = failed or _is_failed_record(rec, set())
    base: Dict[str, Any] = {
        "config": record_config(rec),
        "subject": record_subject(rec),
        "status": record_status(rec, failed),
        "failed": failed,
    }
    reason = (
        rec.get("status_reason") or rec.get("error") or rec.get("skip_reason")
    )
    if reason:
        base["reason"] = str(reason)[:_MAX_REASON_CHARS]
    base["provenance"] = {
        k: rec[k] for k in _PROVENANCE_FIELDS if rec.get(k) is not None
    }
    if rec.get("benchmark_type") != "specdec":
        return [{**base, "metrics": record_metrics(rec)}]
    spec = rec.get("specdec_config") or {}
    shared = {k: spec[k] for k in ("algorithm", "draft_model") if spec.get(k)}
    out = []
    for entry in rec.get("runs") or [{}]:
        sweep = {
            k: entry[k]
            for k in ("draft_length", "concurrency")
            if entry.get(k) is not None
        }
        config = {**base["config"], **shared, **sweep}
        out.append(
            {**base, "config": config, "metrics": specdec_metrics(entry)}
        )
    return out
