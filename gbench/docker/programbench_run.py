#!/usr/bin/env python3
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

"""Container entrypoint driving mini-swe-agent + `programbench eval` inside gbench-programbench."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_CLEAN_AGENT_EXIT_STATUSES = frozenset({
    "Submitted",
    "LimitsExceeded",
    "TimeExceeded",
    "RepeatedFormatError",
    "ContextWindowExceededError",
})


def build_filter_regex(instance_ids: Sequence[str]) -> str:
    """Return an anchored, regex-escaped filter matching `instance_ids`."""
    if not instance_ids:
        return ""
    return "^(?:" + "|".join(re.escape(str(i)) for i in instance_ids) + ")$"


def build_override_config(spec: Dict[str, Any], host_cpus: Optional[int] = None) -> Dict[str, Any]:
    """Build the mini-swe-agent YAML overlay merged on top of built-in `programbench` config.

    Preserves upstream `programbench.yaml` security flags (`--user agent`, `--cap-drop SYS_PTRACE`,
    `--memory 60g`, `--memory-swap 60g`) while clamping `--cpus` to the host CPU count, disabling
    cost-table crashes for local models, and configuring LiteLLM client kwargs + relay `api_base`
    (without embedding `api_key`, which rides only via `OPENAI_API_KEY=EMPTY` in env).
    """
    cpus = max(1, int(host_cpus if host_cpus is not None else (os.cpu_count() or 1)))
    agent_cpus = min(20, cpus)
    task_network = str(spec.get("task_network") or "none")
    model_name = str(spec["model_name"])
    model_kwargs: Dict[str, Any] = {
        "api_base": str(spec["relay_url"]),
    }
    if spec.get("temperature") is not None:
        model_kwargs["temperature"] = float(spec["temperature"])
    if "enable_thinking" in spec:
        model_kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": bool(spec["enable_thinking"])}
        }
    max_output_tokens = spec.get("max_output_tokens")
    if max_output_tokens is None:
        max_output_tokens = spec.get("max_tokens")
    if max_output_tokens is not None:
        model_kwargs["max_tokens"] = int(max_output_tokens)
    for k, v in dict(spec.get("client_kwargs") or {}).items():
        if k not in ("api_key", "custom_llm_provider"):
            model_kwargs[k] = v

    return {
        "agent": {
            "step_limit": int(spec.get("step_limit", 250)),
            "cost_limit": float(spec.get("cost_limit", 0.0)),
        },
        "model": {
            "model_name": f"openai/{model_name}",
            "cost_tracking": "ignore_errors",
            "model_kwargs": model_kwargs,
        },
        "environment": {
            "pull_timeout": 3600,
            "run_args": [
                "--rm",
                "--network", task_network,
                "--cpus", str(agent_cpus),
                "--memory", "60g",
                "--memory-swap", "60g",
                "--user", "agent",
                "--cap-drop", "SYS_PTRACE",
            ],
        },
    }


def build_agent_cmd(
    model_name: str,
    rollout_dir: Path,
    override_path: Path,
    workers: int,
    filter_regex: str,
) -> List[str]:
    """Build `mini-extra programbench` command preserving built-in config + YAML overlay."""
    cmd = [
        "/opt/programbench/.venv/bin/mini-extra",
        "programbench",
        "-c", "programbench",
        "-c", str(override_path),
        "--model", f"openai/{model_name}",
        "--workers", str(workers),
        "--output", str(rollout_dir),
    ]
    if filter_regex:
        cmd.extend(["--filter", filter_regex])
    return cmd


def build_eval_cmd(
    rollout_dir: Path,
    eval_dir: Path,
    workers: int,
    filter_regex: str,
    host_cpus: Optional[int] = None,
) -> List[str]:
    """Build upstream `programbench eval` CLI command (positional source dir, `--output`, `--docker-cpus`)."""
    cpus = max(1, int(host_cpus if host_cpus is not None else (os.cpu_count() or 1)))
    cmd = [
        "/opt/programbench/.venv/bin/programbench",
        "eval",
        str(rollout_dir),
        "--workers", str(workers),
        "--output", str(eval_dir),
        "--docker-cpus", str(min(10, cpus)),
    ]
    if filter_regex:
        cmd.extend(["--filter", filter_regex])
    return cmd


def _read_agent_exit_status(rollout_dir: Path, iid: str) -> Optional[str]:
    traj_path = rollout_dir / iid / f"{iid}.traj.json"
    if not traj_path.is_file():
        return None
    try:
        data = json.loads(traj_path.read_text(encoding="utf-8"))
        info = data.get("info") if isinstance(data, dict) else None
        status = info.get("exit_status") if isinstance(info, dict) else None
        return str(status) if status else None
    except (OSError, ValueError):
        return None


def _summarize_eval_file(eval_file: Path, iid: str, instances_by_id: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Apply upstream `programbench info` filtering (`get_active_branches`/`get_ignored_tests`) when available."""
    raw_text = eval_file.read_text(encoding="utf-8")
    if instances_by_id is not None:
        try:
            from programbench.eval.eval import EvaluationResult
            from programbench.eval.eval_batch import InstanceEvalSummary
            from programbench.utils.load_data import (
                get_active_branches,
                get_expected_tests,
                get_ignored_tests,
            )
            result = EvaluationResult.model_validate_json(raw_text)
            inst = instances_by_id.get(iid)
            if inst is not None:
                active = get_active_branches(inst)
                result = (
                    result.for_branches(active)
                    .only_expected(get_expected_tests(inst))
                    .without_ignored(get_ignored_tests(inst))
                )
            return InstanceEvalSummary.from_eval_result(iid, result).model_dump(mode="json")
        except Exception:
            pass
    return json.loads(raw_text)


def collect_records(
    instance_ids: Sequence[str],
    rollout_dir: Path,
    eval_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Collect filtered per-instance evaluation records and surface agent/submission failures."""
    instances_by_id: Optional[Dict[str, Any]] = None
    try:
        from programbench.utils.load_data import load_all_instances
        instances_by_id = {i["instance_id"]: i for i in load_all_instances(include_tests=True)}
    except Exception:
        instances_by_id = None

    eval_files: Dict[str, Path] = {}
    nested_root = eval_dir / rollout_dir.name
    candidates = list(nested_root.glob("*/*.eval.json")) if nested_root.is_dir() else []
    if not candidates:
        candidates = list(eval_dir.rglob("*.eval.json"))
    for ef in sorted(candidates):
        iid = ef.name[:-len(".eval.json")] if ef.name.endswith(".eval.json") else ef.stem
        eval_files[iid] = ef

    records: Dict[str, Dict[str, Any]] = {}
    target_ids = list(instance_ids) if instance_ids else sorted(eval_files.keys())
    for iid in target_ids:
        exit_status = _read_agent_exit_status(rollout_dir, iid)
        submission_path = rollout_dir / iid / "submission.tar.gz"
        if exit_status and exit_status not in _CLEAN_AGENT_EXIT_STATUSES:
            records[iid] = {
                "instance_id": iid,
                "agent_exit_status": exit_status,
                "harness_error": f"agent_error:{exit_status}",
            }
            continue
        if not submission_path.is_file():
            records[iid] = {
                "instance_id": iid,
                "harness_error": "no_submission",
            }
            continue
        ef = eval_files.get(iid)
        if ef is None:
            continue
        try:
            rec = _summarize_eval_file(ef, iid, instances_by_id)
        except (OSError, ValueError):
            continue
        if exit_status:
            rec["agent_exit_status"] = exit_status
        records[iid] = rec
    return records


def _run_cmd(
    cmd: List[str],
    env: Dict[str, str],
    log_path: Path,
    timeout: Optional[int] = None,
) -> int:
    with log_path.open("w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(
                cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True, timeout=timeout
            )
            return proc.returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[gbench] command timed out after {timeout}s\n")
            return 124


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ProgramBench rollouts and evaluation.")
    parser.add_argument("--spec", required=True, help="Path to JSON run specification.")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    spec: Dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rollout_dir = out_dir / "rollouts"
    eval_dir = out_dir / "eval"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    instance_ids: List[str] = list(spec.get("instance_ids") or [])
    if not instance_ids:
        summary = {
            "agent_returncode": 0,
            "eval_returncode": 0,
            "eval_dir": str(eval_dir),
            "records": {},
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0

    model_name: str = spec["model_name"]
    relay_url: str = spec["relay_url"]
    workers: int = max(1, int(spec.get("workers", 1)))
    tests_dataset: str = spec.get("tests_dataset", "programbench/ProgramBench-Tests")
    tests_ref: str = spec.get("tests_ref", "")
    eval_timeout: int = int(spec.get("eval_timeout", 1800))

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_BASE_URL"] = relay_url
    env["MSWEA_SILENT_STARTUP"] = "1"
    env["MSWEA_COST_TRACKING"] = "ignore_errors"
    if tests_dataset:
        env["PROGRAMBENCH_HF_REPO"] = tests_dataset
    if tests_ref:
        env["PROGRAMBENCH_HF_REVISION"] = tests_ref

    override_path = out_dir / "mini_swe_override.yaml"
    override_cfg = build_override_config(spec)
    # JSON is valid YAML 1.2 and parsed identically by PyYAML without requiring PyYAML at import time.
    override_path.write_text(json.dumps(override_cfg, indent=2), encoding="utf-8")

    filter_regex = build_filter_regex(instance_ids)
    agent_cmd = build_agent_cmd(model_name, rollout_dir, override_path, workers, filter_regex)
    agent_rc = _run_cmd(agent_cmd, env, out_dir / "agent.log")

    has_submissions = any(
        (rollout_dir / iid / "submission.tar.gz").is_file() for iid in instance_ids
    )
    if has_submissions:
        eval_cmd = build_eval_cmd(rollout_dir, eval_dir, workers, filter_regex)
        batch_timeout = (
            eval_timeout * max(1, math.ceil(len(instance_ids) / workers))
            if eval_timeout > 0
            else None
        )
        eval_rc = _run_cmd(eval_cmd, env, out_dir / "eval.log", timeout=batch_timeout)
    else:
        eval_rc = 1

    records = collect_records(instance_ids, rollout_dir, eval_dir)
    summary = {
        "agent_returncode": agent_rc,
        "eval_returncode": eval_rc,
        "rollout_dir": str(rollout_dir),
        "eval_dir": str(eval_dir),
        "records": records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if (agent_rc == 0 and eval_rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
