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

"""DeepSWE (Datacurve) evaluation suite via Harbor 0.28.0 & Docker sandboxes.

DeepSWE (`datacurve/deep-swe`, commit `6d6f134460c137e24c6bb7e1e69954116ea9dbb3`; reference
harness `datacurve-ai/pier`, commit `b26211ed2bbee6d145f6b8c5b80e39f18b296f08`) is a 113-task
Harbor-format agentic software engineering benchmark (`tasks/<task>/task.toml`,
`environment/Dockerfile`, `tests/test.sh` + `test.patch`). Verifiers are 100% deterministic
(no LLM judge).

Because `datacurve/deep-swe` is gated on HuggingFace (`gated: auto`) and builds per-task
Docker images locally:

* `deepswe` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals deepswe`).
* Operators point `GBENCH_DEEPSWE_DATASET_DIR` at a local checkout of `datacurve/deep-swe`
  (either the repo root containing `tasks/<task>/task.toml` or the `tasks/` directory itself).
* Fail-closed gate: if `GBENCH_DEEPSWE_DATASET_DIR` is unset, missing, empty, or holds fewer
  than `FULL_TASK_COUNT` (113) tasks, `check_deepswe_prerequisites` and `run_deepswe` fail
  closed (`infra_required`) unless `GBENCH_DEEPSWE_ALLOW_SAMPLE=1` is explicitly set (sample
  runs are marked `leaderboard_comparable=False`).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_DEEPSWE_TEMPERATURE`), Terminus-2 default `json`
parser, no `max_tokens` (gbench's relay applies `--max-output-tokens` unless
`GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0`).
"""

import contextlib
import os
import re
import shutil
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .base import OfficialSampling
from .swebench_common import infra_required
from . import terminal_bench as _tb

DOCS_URL = "docs/evals/deepswe.md"

#: Datacurve DeepSWE HuggingFace dataset identifier and pinned revision.
DEFAULT_DATASET = "datacurve/deep-swe"
DATASET_REF = "6d6f134460c137e24c6bb7e1e69954116ea9dbb3"
REFERENCE_HARNESS = "datacurve-ai/pier"
REFERENCE_HARNESS_REF = "b26211ed2bbee6d145f6b8c5b80e39f18b296f08"
FULL_TASK_COUNT = 113

#: Local provisioned Harbor task directory (repo root or `tasks/` subdir).
DATASET_DIR_ENV = "GBENCH_DEEPSWE_DATASET_DIR"
#: Opt-in flag allowing <113 tasks for a non-comparable sample run.
ALLOW_SAMPLE_ENV = "GBENCH_DEEPSWE_ALLOW_SAMPLE"

#: DeepSWE default trials per task (1; pass@1).
DEEPSWE_TRIALS = 1

#: Terminus-2 sampling settings for DeepSWE.
DEEPSWE_SAMPLING = OfficialSampling(
    reference=(f"{DEFAULT_DATASET}@{DATASET_REF} (Harbor format, {FULL_TASK_COUNT} tasks, "
               "1 trial per task, deterministic test.sh verifier; Terminus-2 temperature: 1, "
               "parser_name='json', no max_tokens)"),
    temperature=1.0,
    send_max_tokens=False,
)


def dataset_dir() -> Optional[str]:
    """Resolved Harbor task directory from `GBENCH_DEEPSWE_DATASET_DIR`, or None.

    Accepts either a directory containing `<task>/task.toml` directly or a checkout root whose
    `tasks/` subdirectory holds `<task>/task.toml`.
    """
    raw = (os.environ.get(DATASET_DIR_ENV) or "").strip()
    if not raw:
        return None
    root = os.path.abspath(raw)
    if os.path.isdir(root):
        if _tb.local_dataset_task_names(root):
            return root
        nested = os.path.join(root, "tasks")
        if os.path.isdir(nested) and _tb.local_dataset_task_names(nested):
            return nested
    return root


def allow_sample() -> bool:
    """True when `GBENCH_DEEPSWE_ALLOW_SAMPLE` permits fewer than 113 tasks."""
    return (os.environ.get(ALLOW_SAMPLE_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def check_deepswe_prerequisites() -> Tuple[bool, str]:
    """Docker + Harbor 0.28.0 image and provisioned local DeepSWE Harbor dataset (>=113 tasks)."""
    ok, reason = _tb.check_terminal_bench_prerequisites()
    if not ok:
        return False, reason

    local_dir = dataset_dir()
    if not local_dir:
        return False, (f"{DATASET_DIR_ENV} is not set. DeepSWE ({DEFAULT_DATASET}, "
                       f"{FULL_TASK_COUNT} Harbor tasks) is gated on HuggingFace; download it "
                       f"locally and set {DATASET_DIR_ENV} to the checkout root or its `tasks/` "
                       f"directory (see {DOCS_URL}).")
    if not os.path.isdir(local_dir):
        return False, (f"{DATASET_DIR_ENV}={local_dir!r} does not exist or is not a directory "
                       f"(see {DOCS_URL}).")
    tasks = _tb.local_dataset_task_names(local_dir)
    if not tasks:
        return False, (f"{DATASET_DIR_ENV}={local_dir!r} contains no Harbor task subdirectories "
                       f"(expected `<task>/task.toml` or `tasks/<task>/task.toml`; see {DOCS_URL}).")
    if len(tasks) < FULL_TASK_COUNT and not allow_sample():
        return False, (f"{DATASET_DIR_ENV}={local_dir!r} holds only {len(tasks)} task(s), "
                       f"fewer than the full {FULL_TASK_COUNT}-task DeepSWE benchmark. "
                       f"Provision the full dataset or set {ALLOW_SAMPLE_ENV}=1 for a "
                       f"non-comparable sample run (see {DOCS_URL}).")
    return True, ""


_ALLOW_INTERNET_FALSE_RE = re.compile(r"^allow_internet\s*=\s*false\s*$", re.MULTILINE)


def _rewrite_task_toml_for_offline_agent(text: str) -> str:
    """Translate legacy `[environment] allow_internet = false` into Harbor 0.28.0 phase policies.

    DeepSWE's prebuilt task images omit `tmux`, and all 113 `task.toml` files set the deprecated
    `[environment] allow_internet = false`. Harbor 0.28.0 maps that to `NO_NETWORK` during agent
    setup too, so Terminus-2 cannot install `tmux` and fails with `Failed to start tmux session`.
    Keeping `[environment] network_mode = "public"` for setup while explicitly pinning both
    `[agent]` and `[verifier]` to `network_mode = "no-network"` lets Harbor's dynamic egress
    sidecar install `tmux` before locking down the agent and verifier phases to no-network.
    """
    if not _ALLOW_INTERNET_FALSE_RE.search(text):
        return text
    out = _ALLOW_INTERNET_FALSE_RE.sub('network_mode = "public"', text)
    for section in ("agent", "verifier"):
        hdr = re.compile(rf"^\[{section}\]\s*$", re.MULTILINE)
        m = hdr.search(out)
        if m:
            nxt = re.search(r"^\[", out[m.end():], re.MULTILINE)
            body = out[m.end(): m.end() + nxt.start()] if nxt else out[m.end():]
            if not re.search(r"^network_mode\s*=", body, re.MULTILINE):
                out = out[:m.end()] + '\nnetwork_mode = "no-network"' + out[m.end():]
        else:
            out = out.rstrip() + f'\n\n[{section}]\nnetwork_mode = "no-network"\n'
    return out


@contextlib.contextmanager
def _staged_dataset_dir(local_dir: str, tasks: List[str]) -> Iterator[str]:
    """Yield `local_dir`, or a temporary staged copy when any task sets `allow_internet = false`."""
    needs_stage = False
    for name in tasks:
        tp = os.path.join(local_dir, name, "task.toml")
        try:
            with open(tp, encoding="utf-8") as fh:
                if _ALLOW_INTERNET_FALSE_RE.search(fh.read()):
                    needs_stage = True
                    break
        except OSError:
            continue
    if not needs_stage:
        yield local_dir
        return
    with tempfile.TemporaryDirectory(prefix="gbench_deepswe_tasks_") as tmp:
        for name in tasks:
            src = os.path.join(local_dir, name)
            dst = os.path.join(tmp, name)
            shutil.copytree(src, dst, symlinks=True)
            tp = os.path.join(dst, "task.toml")
            if os.path.isfile(tp):
                with open(tp, encoding="utf-8") as fh:
                    raw = fh.read()
                rewritten = _rewrite_task_toml_for_offline_agent(raw)
                if rewritten != raw:
                    with open(tp, "w", encoding="utf-8") as fh:
                        fh.write(rewritten)
        yield tmp


def run_deepswe(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Datacurve DeepSWE (113 Harbor tasks) via Harbor 0.28.0."""
    ok, reason = check_deepswe_prerequisites()
    if not ok:
        raise infra_required("deepswe", reason, DOCS_URL)

    local_dir = dataset_dir()
    assert local_dir is not None
    tasks = _tb.local_dataset_task_names(local_dir)
    is_sample = len(tasks) < FULL_TASK_COUNT

    extra_reasons: List[str] = []
    if is_sample:
        extra_reasons.append(
            f"{ALLOW_SAMPLE_ENV}=1 sample run ({len(tasks)} of {FULL_TASK_COUNT} tasks "
            f"in {DATASET_DIR_ENV})"
        )

    with _staged_dataset_dir(local_dir, tasks) as run_dir:
        spec = _tb.HarborSuiteSpec(
            suite_name="deepswe",
            docs_url=DOCS_URL,
            dataset_name=DEFAULT_DATASET,
            dataset_ref=DATASET_REF,
            full_task_count=len(tasks) if is_sample else FULL_TASK_COUNT,
            default_trials=DEEPSWE_TRIALS,
            sampling=DEEPSWE_SAMPLING,
            trials_label=f"DeepSWE default ({DEEPSWE_TRIALS} trial per task)",
            leaderboard_temp_note="DeepSWE runs terminus-2 at temperature 1",
            dataset_path_override=run_dir,
            extra_comparability_reasons=tuple(extra_reasons),
            extra_result_fields=(
                ("dataset_dir", local_dir),
                ("allow_sample", is_sample),
                ("reference_harness", f"{REFERENCE_HARNESS}@{REFERENCE_HARNESS_REF}"),
            ),
            seed_name="deepswe",
            progress_label="DEEPSWE",
        )
        return _tb.run_harbor_suite(
            spec, model_name, base_url,
            concurrency=concurrency, enable_thinking=enable_thinking, **kwargs)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the shards of one deepswe run (`gbench --merge`)."""
    return _tb.merge_harbor_shards(
        results,
        suite_name="deepswe",
        full_task_count=FULL_TASK_COUNT,
        default_trials=DEEPSWE_TRIALS,
    )
