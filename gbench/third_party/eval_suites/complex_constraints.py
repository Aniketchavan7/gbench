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

"""Surge AI ComplexConstraints (v1.1) evaluation suite via Harbor 0.28.0 & Docker sandboxes.

ComplexConstraints (Surge AI, `surgeai/ComplexConstraints-v1.1`, commit
`13a702ac6ea99312064f909cf6e001d5bc5c589a`) is a 75-task Harbor-format instruction-following
and multi-constraint satisfaction benchmark. The full 75-task Harbor dataset is
private/provisioned (HuggingFace publishes only 2 public sample tasks). Consequently:

* `complex_constraints` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly
  via `--evals complex_constraints`).
* Operators point `GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR` at a local provisioned Harbor task
  directory (`<dir>/<task>/task.toml`).
* Fail-closed gate: if `GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR` is unset, missing, empty, or
  holds fewer than `FULL_TASK_COUNT` (75) tasks, `check_complex_constraints_prerequisites` and
  `run_complex_constraints` fail closed (`infra_required`) unless
  `GBENCH_COMPLEX_CONSTRAINTS_ALLOW_SAMPLE=1` is explicitly set (e.g., to smoke-test the 2
  public sample tasks; sample runs are marked `leaderboard_comparable=False`).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_COMPLEX_CONSTRAINTS_TEMPERATURE`), Terminus-2 default
`json` parser, no `max_tokens` (gbench's relay applies `--max-output-tokens` unless
`GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0`).

Verifier / LLM Judge: ComplexConstraints' verifier runs `harbor-rewardkit` (`judge.toml` +
`prompt_template.md` targeting Gemini). gbench NEVER hands a real Gemini key to the harness
or verifier container: it runs a host-side `gemini_relay.GeminiRelay` listening on Docker's
auto-detected bridge gateway (`<gateway>:<port>`) and forwards only
`--verifier-env GEMINI_API_KEY=<placeholder>`, `GEMINI_API_BASE=http://<gateway>:<port>/v1beta`, and
`REWARDKIT_JUDGE=gemini/<model>`.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

from . import gemini_relay
from . import terminal_bench as _tb
from .base import OfficialSampling, gemini_api_keys, gemini_key_live_valid, judge_cascade
from .swebench_common import infra_required

DOCS_URL = "docs/evals/complex_constraints.md"

#: Surge AI ComplexConstraints v1.1 reference identifier.
DEFAULT_DATASET = "surgeai/ComplexConstraints-v1.1"
DATASET_REF = "13a702ac6ea99312064f909cf6e001d5bc5c589a"
FULL_TASK_COUNT = 75

#: Required local provisioned Harbor task directory for ComplexConstraints.
DATASET_DIR_ENV = "GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR"
#: Opt-in flag allowing <75 tasks (e.g., the 2 public HuggingFace sample tasks).
ALLOW_SAMPLE_ENV = "GBENCH_COMPLEX_CONSTRAINTS_ALLOW_SAMPLE"

#: ComplexConstraints default trials per task (1).
COMPLEX_CONSTRAINTS_TRIALS = 1

#: Terminus-2 sampling settings for ComplexConstraints.
COMPLEX_CONSTRAINTS_SAMPLING = OfficialSampling(
    reference=("surgeai/ComplexConstraints-v1.1 (Harbor format, 75 tasks, 1 trial per task, "
               "harbor-rewardkit Gemini judge; Terminus-2 temperature: 1, "
               "parser_name='json', no max_tokens)"),
    temperature=1.0,
    send_max_tokens=False,
)


def dataset_dir() -> Optional[str]:
    """Local Harbor task directory from `GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR`, or None."""
    raw = (os.environ.get(DATASET_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def allow_sample() -> bool:
    """True when `GBENCH_COMPLEX_CONSTRAINTS_ALLOW_SAMPLE` permits fewer than 75 tasks."""
    return (os.environ.get(ALLOW_SAMPLE_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def judge_model_name() -> str:
    """Gemini judge model forwarded to rewardkit via GeminiRelay."""
    return judge_cascade()[0]


def check_complex_constraints_prerequisites() -> Tuple[bool, str]:
    """Docker + Harbor 0.28.0 image, provisioned local dataset dir (>=75 tasks), and Gemini key."""
    ok, reason = _tb.check_terminal_bench_prerequisites()
    if not ok:
        return False, reason

    local_dir = dataset_dir()
    if not local_dir:
        return False, (
            f"{DATASET_DIR_ENV} is not set. ComplexConstraints' full {FULL_TASK_COUNT}-task "
            f"Harbor dataset is private/provisioned; set {DATASET_DIR_ENV} to a local directory "
            f"of Harbor tasks (`<task>/task.toml`; see {DOCS_URL})."
        )
    if not os.path.isdir(local_dir):
        return False, (
            f"{DATASET_DIR_ENV}={local_dir!r} does not exist or is not a directory "
            f"(see {DOCS_URL})."
        )
    tasks = _tb.local_dataset_task_names(local_dir)
    if not tasks:
        return False, (
            f"{DATASET_DIR_ENV}={local_dir!r} contains no Harbor task subdirectories "
            f"(expected `<task>/task.toml`; see {DOCS_URL})."
        )
    if len(tasks) < FULL_TASK_COUNT and not allow_sample():
        return False, (
            f"{DATASET_DIR_ENV}={local_dir!r} holds only {len(tasks)} task(s), fewer than the "
            f"full {FULL_TASK_COUNT}-task ComplexConstraints benchmark. Provision the full "
            f"dataset or set {ALLOW_SAMPLE_ENV}=1 for a non-comparable sample run "
            f"(see {DOCS_URL})."
        )

    keys = gemini_api_keys()
    if not keys:
        return False, (
            "ComplexConstraints scores outputs with harbor-rewardkit via GeminiRelay; "
            f"set GEMINI_API_KEY or GEMINI_API_KEYS (see {DOCS_URL})."
        )
    live_ok, live_why = gemini_key_live_valid(",".join(keys))
    if not live_ok:
        return False, (
            f"Gemini judge key check failed for complex_constraints: {live_why} "
            f"(see {DOCS_URL})."
        )
    return True, ""


def run_complex_constraints(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Surge AI ComplexConstraints (v1.1) evaluation suite via Harbor 0.28.0 + GeminiRelay."""
    ok, reason = check_complex_constraints_prerequisites()
    if not ok:
        raise infra_required("complex_constraints", reason, DOCS_URL)

    local_dir = dataset_dir()
    assert local_dir is not None
    tasks = _tb.local_dataset_task_names(local_dir)
    is_sample = len(tasks) < FULL_TASK_COUNT
    judge_model = judge_model_name()
    rewardkit_judge = (judge_model if judge_model.startswith("gemini/")
                       else f"gemini/{judge_model}")

    bind_host = gemini_relay.network_gateway("complex_constraints", "bridge", docs_url=DOCS_URL)
    relay = gemini_relay.GeminiRelay(
        "complex_constraints", bind_host, docs_url=DOCS_URL,
        name="complex-constraints-judge-relay",
    ).start()
    try:
        extra_reasons: List[str] = []
        if is_sample:
            extra_reasons.append(
                f"{ALLOW_SAMPLE_ENV}=1 sample run ({len(tasks)} of {FULL_TASK_COUNT} tasks "
                f"in {DATASET_DIR_ENV})"
            )
        spec = _tb.HarborSuiteSpec(
            suite_name="complex_constraints",
            docs_url=DOCS_URL,
            dataset_name=DEFAULT_DATASET,
            dataset_ref=DATASET_REF,
            full_task_count=len(tasks) if is_sample else FULL_TASK_COUNT,
            default_trials=COMPLEX_CONSTRAINTS_TRIALS,
            sampling=COMPLEX_CONSTRAINTS_SAMPLING,
            trials_label=f"ComplexConstraints default ({COMPLEX_CONSTRAINTS_TRIALS} trial per task)",
            leaderboard_temp_note="ComplexConstraints runs terminus-2 at temperature 1",
            dataset_path_override=local_dir,
            verifier_env=(
                ("GEMINI_API_KEY", relay.placeholder),
                ("GEMINI_API_BASE", relay.native_base_url),
                ("REWARDKIT_JUDGE", rewardkit_judge),
            ),
            extra_comparability_reasons=tuple(extra_reasons),
            extra_result_fields=(
                ("judge_model", rewardkit_judge),
                ("dataset_dir", local_dir),
                ("allow_sample", is_sample),
            ),
            seed_name="complex_constraints",
            progress_label="COMPLEX_CONSTRAINTS",
        )
        result = _tb.run_harbor_suite(
            spec, model_name, base_url,
            concurrency=concurrency, enable_thinking=enable_thinking, **kwargs)
    finally:
        relay.stop()

    return _tb.finalize_judge_relay_result(
        result, relay.record(), suite_name="complex_constraints", docs_url=DOCS_URL
    )


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the shards of one complex_constraints run (`gbench --merge`)."""
    return _tb.merge_harbor_shards(
        results,
        suite_name="complex_constraints",
        full_task_count=FULL_TASK_COUNT,
        default_trials=COMPLEX_CONSTRAINTS_TRIALS,
    )
