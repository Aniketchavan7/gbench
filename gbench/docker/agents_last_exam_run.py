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

"""Container entrypoint driving `python -m ale_run run` (rdi-berkeley/agents-last-exam)."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ALE_REPO = Path("/opt/ale/agents-last-exam")
ALE_PYTHON = ALE_REPO / ".venv" / "bin" / "python"
DEFAULT_DOCKER_IMAGE_NAME = "ale-ubuntu22-docker-v1-1"
DEFAULT_PROMPT_SUFFIX = (
    "Complete the task fully autonomously; no user will intervene.\n"
    "When finished, terminate all child processes you started.\n"
    "The user will evaluate your performance based on your delivered artifacts.\n"
)


def resolve_local_data_root(data_dir: str) -> str:
    """Resolve `task_data_source: local:<root>` for both archive (`<root>/<domain>/<task>`)
    and HF repo (`<root>/tasks/<domain>/<task>`) directory layouts."""
    root = Path(data_dir)
    tasks_sub = root / "tasks"
    if tasks_sub.is_dir():
        for dom in tasks_sub.iterdir():
            if dom.is_dir() and not dom.name.startswith("."):
                for task in dom.iterdir():
                    if task.is_dir() and not task.name.startswith("."):
                        return str(tasks_sub)
    return str(root)


def build_agent_config(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build upstream `terminus_2` YAML config routed through gbench's host-side EndpointRelay."""
    model_name = str(spec["model_name"])
    if not model_name.startswith("openai/"):
        model_name = f"openai/{model_name}"
    cfg: Dict[str, Any] = {
        "provider": "direct",
        "max_turns": int(spec.get("max_turns", -1)),
        "record_terminal_session": bool(spec.get("record_terminal_session", True)),
        "base_url": str(spec["relay_url"]),
        "api_key": "EMPTY",
    }
    if spec.get("temperature") is not None:
        cfg["temperature"] = float(spec["temperature"])
    return {
        "harness": str(spec.get("agent", "terminus_2")),
        "model": model_name,
        "config": cfg,
    }


def build_environment_config(spec: Dict[str, Any], effective_data_root: str) -> Dict[str, Any]:
    """Build upstream Docker environment YAML omitting `gcs_sa_key` (no GCP secret required)."""
    docker_cfg: Dict[str, Any] = {
        "shm_size": "2g",
        "resolution": [1024, 768],
    }
    sandbox_image = str(spec.get("sandbox_image") or "").strip()
    if sandbox_image:
        docker_cfg["image_ref"] = sandbox_image
    return {
        "snapshots": {
            "cpu-free-ubuntu": {
                "provider": "docker",
                "image": DEFAULT_DOCKER_IMAGE_NAME,
                "docker": docker_cfg,
            }
        },
        "task_data_source": f"local:{effective_data_root}",
        "output_path": None,
    }


def build_experiment_config(
    agent_yaml: Path,
    env_yaml: Path,
    tasks_txt: Path,
    results_dir: Path,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Build upstream `experiment.yaml` consumed by `python -m ale_run run`."""
    return {
        "name": "gbench_ale",
        "agents": [str(agent_yaml)],
        "environment": str(env_yaml),
        "tasks": str(tasks_txt),
        "output": {
            "root": str(results_dir),
        },
        "concurrency": max(1, int(spec.get("workers", 1))),
        "wall_time_s": int(spec.get("wall_time_s", 7200)),
        "auto_resume": False,
        "max_attempts": 1,
        "cleanup_mode": "delete",
        "prompt_suffix": DEFAULT_PROMPT_SUFFIX,
    }


def build_ale_cmd(exp_yaml: Path, python_bin: Path = ALE_PYTHON) -> List[str]:
    return [str(python_bin), "-m", "ale_run", "run", str(exp_yaml), "--disable-resume"]


def collect_ale_records(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Collect upstream `run.json` + sibling `eval_result.json` outputs keyed by `<domain>/<task>`."""
    records: Dict[str, Dict[str, Any]] = {}
    for run_json in sorted(results_dir.rglob("run.json")):
        try:
            run_meta = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(run_meta, dict):
            continue
        task_info = run_meta.get("task") if isinstance(run_meta.get("task"), dict) else {}
        task_path = str(task_info.get("path") or "").strip()
        if task_path.startswith("tasks/"):
            task_id = task_path[len("tasks/"):]
        elif task_path:
            task_id = task_path
        else:
            slug = str(task_info.get("slug") or run_json.parent.parent.parent.name)
            task_id = slug.replace("__", "/", 1)
        domain = task_id.split("/", 1)[0] if "/" in task_id else "general"

        eval_res: Dict[str, Any] = {}
        eval_json = run_json.parent / "eval_result.json"
        if eval_json.is_file():
            try:
                loaded = json.loads(eval_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    eval_res = loaded
            except (OSError, ValueError):
                eval_res = {}

        timings = run_meta.get("timings") if isinstance(run_meta.get("timings"), dict) else {}
        records[task_id] = {
            "task_id": task_id,
            "domain": domain,
            "status": run_meta.get("status"),
            "score": run_meta.get("score"),
            "eval_status": eval_res.get("eval_status"),
            "eval_score": eval_res.get("score"),
            "eval_error": eval_res.get("error"),
            "termination": run_meta.get("termination"),
            "duration_s": timings.get("duration_s"),
            "usage": run_meta.get("usage"),
            "run_dir": str(run_json.parent),
        }
    return records


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Agent's Last Exam via python -m ale_run.")
    parser.add_argument("--spec", required=True, help="Path to JSON run specification.")
    args = parser.parse_args(argv)

    spec: Dict[str, Any] = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_dir / "ale_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "ale_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    task_ids = [str(t).strip() for t in (spec.get("task_ids") or []) if str(t).strip()]
    if not task_ids:
        summary = {
            "returncode": 0,
            "results_dir": str(results_dir),
            "records": {},
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0

    effective_data_root = resolve_local_data_root(str(spec["data_dir"]))
    agent_yaml = cfg_dir / "agent.yaml"
    env_yaml = cfg_dir / "environment.yaml"
    tasks_txt = cfg_dir / "tasks.txt"
    exp_yaml = cfg_dir / "experiment.yaml"

    # JSON is valid YAML 1.2 and parsed natively by PyYAML without requiring PyYAML in host unit tests.
    agent_yaml.write_text(json.dumps(build_agent_config(spec), indent=2), encoding="utf-8")
    env_yaml.write_text(
        json.dumps(build_environment_config(spec, effective_data_root), indent=2), encoding="utf-8"
    )
    tasks_txt.write_text("\n".join(task_ids) + "\n", encoding="utf-8")
    exp_yaml.write_text(
        json.dumps(build_experiment_config(agent_yaml, env_yaml, tasks_txt, results_dir, spec), indent=2),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONUNBUFFERED"] = "1"
    # Force Cua SDK PostHog, OpenTelemetry, and common analytics off even if
    # the caller launches the container without gbench's -e flags.
    env.update({
        "CUA_TELEMETRY": "false",
        "CUA_TELEMETRY_ENABLED": "false",
        "CUA_TELEMETRY_DISABLED": "1",
        "OTEL_SDK_DISABLED": "true",
        "DO_NOT_TRACK": "1",
        "POSTHOG_DISABLED": "true",
        "ANONYMIZED_TELEMETRY": "false",
    })

    cmd = build_ale_cmd(exp_yaml)
    log_path = out_dir / "ale_run.log"
    run_error: Optional[str] = None
    rc = 1
    try:
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                cmd,
                cwd=str(ALE_REPO),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
            )
            rc = proc.returncode
    except Exception as e:
        run_error = f"{type(e).__name__}: {e}"
        log_path.write_text(f"[gbench] ale_run invocation failed: {run_error}\n", encoding="utf-8")
        rc = 1

    records = collect_ale_records(results_dir)
    summary: Dict[str, Any] = {
        "returncode": rc,
        "results_dir": str(results_dir),
        "effective_data_root": effective_data_root,
        "records": records,
    }
    if run_error:
        summary["error"] = run_error
    if rc != 0 or not records:
        if log_path.is_file():
            summary["log_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
