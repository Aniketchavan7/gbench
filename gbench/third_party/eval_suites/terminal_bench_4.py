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

"""Official Terminal-Bench 4 (v4.1.0) evaluation suite via Harbor 0.28.0 & Docker sandboxes.

Runs on the pinned Harbor 0.28.0 harness image (`terminal_bench.HARBOR_IMAGE_DEFAULT`),
against the content-hash-pinned Harbor Hub dataset
`terminal-bench/terminal-bench@sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da`
(66 tasks, tagged `4.1.0` / `4.0.0`).

Opt-in CPU-only variant: setting `GBENCH_TB4_CPU_ONLY=1` selects the official CPU-only
companion package
`terminal-bench/terminal-bench-cpu-only@sha256:ff571d9450cd190a7c4b3b5e0d53cb287943c3de493a3c443efceeaf2c7a7a73`
(63 tasks; omits the 3 GPU-requiring tasks `fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, and
`math-eval-grader`). Because 3 tasks are omitted, CPU-only runs are marked
`leaderboard_comparable=False` with an explicit reason.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_TERMINAL_BENCH_4_TEMPERATURE`), Terminus-2 default
`json` parser, no `max_tokens` (gbench's relay applies `--max-output-tokens` unless
`GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0`).

All Harbor execution guarantees (no host credentials in the harness container, EndpointRelay
on 127.0.0.1, cloud metadata server gate, dataset caching & task-image pre-pull, deterministic
sharding via `--include-task-name`, trial exception & DNS harness-error attribution, and shard
merging) are shared directly with `terminal_bench`.
"""

import os
import subprocess
import uuid
from typing import Any, Dict, List, Tuple

from .base import OfficialSampling
from .swebench_common import infra_required
from . import terminal_bench as _tb

DOCS_URL = "docs/evals/terminal_bench_4.md"

#: Canonical Terminal-Bench 4.1.0 dataset on Harbor Hub (66 tasks).
DEFAULT_DATASET = "terminal-bench/terminal-bench"
DATASET_REF = "sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da"
DATASET_SPEC = f"{DEFAULT_DATASET}@{DATASET_REF}"
FULL_TASK_COUNT = 66

#: Official CPU-only Terminal-Bench 4.1.0 package on Harbor Hub (63 tasks; omits the 3 GPU tasks).
CPU_ONLY_DATASET = "terminal-bench/terminal-bench-cpu-only"
CPU_ONLY_DATASET_REF = "sha256:ff571d9450cd190a7c4b3b5e0d53cb287943c3de493a3c443efceeaf2c7a7a73"
CPU_ONLY_DATASET_SPEC = f"{CPU_ONLY_DATASET}@{CPU_ONLY_DATASET_REF}"
CPU_ONLY_TASK_COUNT = 63
CPU_ONLY_ENV = "GBENCH_TB4_CPU_ONLY"

#: Official Terminal-Bench 4 leaderboard minimum trials per task (SUBMIT.md: >= 5).
TERMINAL_BENCH_4_TRIALS = 5

#: Official Terminus-2 sampling settings for Terminal-Bench 4.
TERMINAL_BENCH_4_SAMPLING = OfficialSampling(
    reference=("terminal-bench/terminal-bench v4.1.0 (SUBMIT.md: >= 5 trials per task, "
               "temperature: 1, parser_name='json', no max_tokens, timeout_multiplier=1.0, "
               "no resource overrides)"),
    temperature=1.0,
    send_max_tokens=False,
)


def is_cpu_only() -> bool:
    """True when `GBENCH_TB4_CPU_ONLY` opts into the 63-task CPU-only package."""
    return (os.environ.get(CPU_ONLY_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _probe_docker_nvidia_gpu() -> Tuple[bool, str]:
    """Verify Docker can allocate an NVIDIA GPU via the exact DeviceRequest Harbor uses."""
    probe_name = f"gbench-tb4-gpu-probe-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker", "run", "--rm", "--name", probe_name, "--pull", "never", "--network", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--gpus", "driver=nvidia,count=1",
        "--entrypoint", "true", _tb.harbor_image(),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            env=_tb._credential_free_env(),
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        try:
            subprocess.run(
                ["docker", "rm", "-f", probe_name],
                capture_output=True,
                text=True,
                timeout=30,
                env=_tb._credential_free_env(),
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        detail = str(exc).strip() or type(exc).__name__
        return False, (
            f"Docker NVIDIA GPU preflight probe failed ({detail}). The full "
            f"{FULL_TASK_COUNT}-task terminal_bench_4 suite includes 3 GPU tasks "
            "(fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader). Configure "
            "nvidia-container-toolkit for Docker (e.g. `nvidia-ctk runtime configure "
            f"--runtime=docker` and restart dockerd), or set {CPU_ONLY_ENV}=1 to run "
            f"the {CPU_ONLY_TASK_COUNT}-task CPU-only package (see {DOCS_URL})."
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = str(exc).strip() or type(exc).__name__
        return False, (
            f"Docker NVIDIA GPU preflight probe failed ({detail}). The full "
            f"{FULL_TASK_COUNT}-task terminal_bench_4 suite includes 3 GPU tasks "
            "(fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader). Configure "
            "nvidia-container-toolkit for Docker (e.g. `nvidia-ctk runtime configure "
            f"--runtime=docker` and restart dockerd), or set {CPU_ONLY_ENV}=1 to run "
            f"the {CPU_ONLY_TASK_COUNT}-task CPU-only package (see {DOCS_URL})."
        )
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        err_lines = [
            ln.strip() for ln in detail.splitlines()
            if ln.strip() and not ln.strip().startswith("Run 'docker")
        ]
        tail = err_lines[0] if err_lines else f"exit code {proc.returncode}"
        return False, (
            f"Docker cannot allocate an NVIDIA GPU for terminal_bench_4 ({tail}). "
            f"The full {FULL_TASK_COUNT}-task suite includes 3 GPU tasks "
            "(fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader). Install and "
            "configure nvidia-container-toolkit for Docker (`nvidia-ctk runtime "
            f"configure --runtime=docker` and restart dockerd), or set {CPU_ONLY_ENV}=1 "
            f"to run the {CPU_ONLY_TASK_COUNT}-task CPU-only package (see {DOCS_URL})."
        )
    return True, ""


def check_terminal_bench_4_prerequisites() -> Tuple[bool, str]:
    """Docker CLI/daemon, unix socket, Harbor 0.28.0 image, and NVIDIA GPU support (unless CPU-only)."""
    ok, reason = _tb.check_terminal_bench_prerequisites()
    if not ok:
        return False, reason
    if is_cpu_only():
        return True, ""
    return _probe_docker_nvidia_gpu()


def _spec() -> _tb.HarborSuiteSpec:
    cpu_only = is_cpu_only()
    if cpu_only:
        dataset_name = CPU_ONLY_DATASET
        dataset_ref = CPU_ONLY_DATASET_REF
        task_count = CPU_ONLY_TASK_COUNT
        extra_reasons = (
            f"{CPU_ONLY_ENV}=1 selected the {CPU_ONLY_TASK_COUNT}-task CPU-only package "
            f"({CPU_ONLY_DATASET}), omitting the 3 GPU tasks (fp8-rmsnorm-gemm, "
            "jax-speedrun-gpu, math-eval-grader) from the full 66-task TB4.1 set",
        )
    else:
        dataset_name = DEFAULT_DATASET
        dataset_ref = DATASET_REF
        task_count = FULL_TASK_COUNT
        extra_reasons = ()
    return _tb.HarborSuiteSpec(
        suite_name="terminal_bench_4",
        docs_url=DOCS_URL,
        dataset_name=dataset_name,
        dataset_ref=dataset_ref,
        full_task_count=task_count,
        default_trials=TERMINAL_BENCH_4_TRIALS,
        sampling=TERMINAL_BENCH_4_SAMPLING,
        trials_label=(f"TB4.1 leaderboard minimum (SUBMIT.md: at least "
                      f"{TERMINAL_BENCH_4_TRIALS} trials per task)"),
        leaderboard_temp_note="the TB4.1 leaderboard runs terminus-2 at temperature 1",
        extra_comparability_reasons=extra_reasons,
        extra_result_fields=(("cpu_only", cpu_only),),
        seed_name="terminal_bench_4",
        progress_label="TERMINAL_BENCH_4",
    )


def run_terminal_bench_4(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run official Terminal-Bench 4 (v4.1.0) evaluation suite via Harbor 0.28.0."""
    ok, reason = check_terminal_bench_4_prerequisites()
    if not ok:
        raise infra_required("terminal_bench_4", reason, DOCS_URL)
    return _tb.run_harbor_suite(
        _spec(), model_name, base_url,
        concurrency=concurrency, enable_thinking=enable_thinking, **kwargs)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the shards of one terminal_bench_4 run (`gbench --merge`)."""
    cpu_only = any(bool(r.get("cpu_only")) for r in results)
    full_count = CPU_ONLY_TASK_COUNT if cpu_only else FULL_TASK_COUNT
    return _tb.merge_harbor_shards(
        results,
        suite_name="terminal_bench_4",
        full_task_count=full_count,
        default_trials=TERMINAL_BENCH_4_TRIALS,
    )
