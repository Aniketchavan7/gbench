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

"""Scale AI SWE-Atlas QnA evaluation suite via Harbor 0.28.0 & Docker sandboxes.

Runs on the pinned Harbor 0.28.0 harness image (`terminal_bench.HARBOR_IMAGE_DEFAULT`),
against the content-hash-pinned Harbor Hub dataset
`scale-ai/swe-atlas-qna@sha256:0e26bc0313ae2fc6f912b67b928e648c7f20d17d91f765f702a93042ce5be0e4`
(124 repository codebase-comprehension Q&A tasks, v1.0.0 / `latest`).

Opt-in local v1.1 dataset: setting `GBENCH_SWE_ATLAS_DATASET_DIR` to a local Harbor task
directory (such as `data/qa` from `scaleapi/SWE-Atlas@b3cdddf44414c0ccca50c6e89fe978bb4d844d26`)
runs `harbor run -p <dir>` mounted read-only at the same path inside the harness container.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_SWE_ATLAS_QNA_TEMPERATURE`), Terminus-2 default
`json` parser, no `max_tokens` (gbench's relay applies `--max-output-tokens` unless
`GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0`).

Verifier / LLM Judge: SWE-Atlas QnA scores each task's `/app/answer.md` against a rubric using
an OpenAI-compatible LLM judge configured via `--verifier-env` (`JUDGE_API_KEY`,
`JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_VOTES=3`). gbench NEVER hands a real Gemini API key to
the harness or verifier container: it runs a host-side `gemini_relay.GeminiRelay` listening on
Docker's default bridge gateway (`172.17.0.1:<port>/v1beta/openai`) and passes only the per-run
placeholder key. Because gbench scores with Gemini via `GeminiRelay` and runs `terminus-2`
(while the upstream Scale AI leaderboard uses `openai/gpt-6.1-sol` as judge and Claude Code /
Codex scaffolds), runs are explicitly marked `leaderboard_comparable=False`.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

from .base import OfficialSampling, gemini_api_keys, gemini_key_live_valid, judge_cascade
from . import gemini_relay
from .swebench_common import infra_required
from . import terminal_bench as _tb

DOCS_URL = "docs/evals/swe_atlas_qna.md"

#: Canonical SWE-Atlas QnA v1.0.0 dataset on Harbor Hub (124 tasks).
DEFAULT_DATASET = "scale-ai/swe-atlas-qna"
DATASET_REF = "sha256:0e26bc0313ae2fc6f912b67b928e648c7f20d17d91f765f702a93042ce5be0e4"
DATASET_SPEC = f"{DEFAULT_DATASET}@{DATASET_REF}"
FULL_TASK_COUNT = 124

#: Optional local Harbor task directory override (e.g. SWE-Atlas v1.1 `data/qa` checkout).
DATASET_DIR_ENV = "GBENCH_SWE_ATLAS_DATASET_DIR"
#: Upstream SWE-Atlas judge majority-vote count (default 3).
JUDGE_VOTES_ENV = "GBENCH_SWE_ATLAS_JUDGE_VOTES"
DEFAULT_JUDGE_VOTES = 3

#: Official SWE-Atlas protocol runs 3 trials per task (`scaleapi/SWE-Atlas`).
SWE_ATLAS_QNA_TRIALS = 3

#: Terminus-2 sampling settings for SWE-Atlas QnA.
SWE_ATLAS_QNA_SAMPLING = OfficialSampling(
    reference=("scale-ai/swe-atlas-qna v1.0.0 (scaleapi/SWE-Atlas: 3 trials per task, "
               "3-vote rubric judge; Terminus-2 temperature: 1, parser_name='json', "
               "no max_tokens)"),
    temperature=1.0,
    send_max_tokens=False,
)


def dataset_dir_override() -> Optional[str]:
    """Optional local Harbor task directory from `GBENCH_SWE_ATLAS_DATASET_DIR`, or None."""
    raw = (os.environ.get(DATASET_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def judge_votes() -> int:
    """Rubric judge majority-vote count (`GBENCH_SWE_ATLAS_JUDGE_VOTES`, default 3)."""
    raw = (os.environ.get(JUDGE_VOTES_ENV) or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return DEFAULT_JUDGE_VOTES


def judge_model_name() -> str:
    """Gemini judge model forwarded to the SWE-Atlas verifier via GeminiRelay."""
    return judge_cascade()[0]


def check_swe_atlas_qna_prerequisites() -> Tuple[bool, str]:
    """Docker + Harbor 0.28.0 harness image, optional local dataset dir, and live Gemini key."""
    ok, reason = _tb.check_terminal_bench_prerequisites()
    if not ok:
        return False, reason

    local_dir = dataset_dir_override()
    if local_dir is not None:
        if not os.path.isdir(local_dir):
            return False, (f"{DATASET_DIR_ENV}={local_dir!r} does not exist or is not a "
                           f"directory (see {DOCS_URL}).")
        tasks = _tb.local_dataset_task_names(local_dir)
        if not tasks:
            return False, (f"{DATASET_DIR_ENV}={local_dir!r} contains no Harbor task "
                           f"subdirectories (expected `<task>/task.toml`; see {DOCS_URL}).")

    keys = gemini_api_keys()
    if not keys:
        return False, ("SWE-Atlas QnA scores answers with an LLM rubric judge via GeminiRelay; "
                       f"set GEMINI_API_KEY or GEMINI_API_KEYS (see {DOCS_URL}).")
    live_ok, live_why = gemini_key_live_valid(",".join(keys))
    if not live_ok:
        return False, (f"Gemini judge key check failed for swe_atlas_qna: {live_why} "
                       f"(see {DOCS_URL}).")
    return True, ""


def run_swe_atlas_qna(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Scale AI SWE-Atlas QnA evaluation suite via Harbor 0.28.0 + GeminiRelay judge."""
    ok, reason = check_swe_atlas_qna_prerequisites()
    if not ok:
        raise infra_required("swe_atlas_qna", reason, DOCS_URL)

    local_dir = dataset_dir_override()
    votes = judge_votes()
    judge_model = judge_model_name()

    bind_host = gemini_relay.network_gateway("swe_atlas_qna", "bridge", docs_url=DOCS_URL)
    relay = gemini_relay.GeminiRelay(
        "swe_atlas_qna", bind_host, docs_url=DOCS_URL, name="swe-atlas-qna-judge-relay"
    ).start()
    try:
        extra_reasons: List[str] = [
            (f"scored with Gemini judge ({judge_model}, {votes} vote(s)) via GeminiRelay and "
             "Terminus-2 agent (upstream SWE-Atlas QnA leaderboard uses openai/gpt-6.1-sol "
             "judge and Claude Code / Codex scaffolds)")
        ]
        if local_dir is not None:
            local_count = len(_tb.local_dataset_task_names(local_dir))
            extra_reasons.append(
                f"local dataset directory {DATASET_DIR_ENV} ({local_count} tasks) instead of "
                f"pinned Harbor Hub package {DATASET_SPEC}"
            )
            full_count = local_count
        else:
            full_count = FULL_TASK_COUNT

        spec = _tb.HarborSuiteSpec(
            suite_name="swe_atlas_qna",
            docs_url=DOCS_URL,
            dataset_name=DEFAULT_DATASET,
            dataset_ref=DATASET_REF,
            full_task_count=full_count,
            default_trials=SWE_ATLAS_QNA_TRIALS,
            sampling=SWE_ATLAS_QNA_SAMPLING,
            trials_label=(f"SWE-Atlas QnA protocol ({SWE_ATLAS_QNA_TRIALS} trials per task)"),
            leaderboard_temp_note="SWE-Atlas QnA runs terminus-2 at temperature 1",
            dataset_path_override=local_dir,
            verifier_env=(
                # Harbor Hub v1.0.0 task.toml declares EVAL_API_KEY/EVAL_BASE_URL/EVAL_MODEL
                # (defaulting to ${OPENAI_API_KEY}/${OPENAI_API_BASE}); overriding them here
                # satisfies Harbor's env-var validation and routes evaluate_answer.py through
                # GeminiRelay. Keep JUDGE_* alongside for local v1.1 (scaleapi/SWE-Atlas) tasks.
                ("EVAL_API_KEY", relay.placeholder),
                ("EVAL_BASE_URL", relay.openai_base_url),
                ("EVAL_MODEL", judge_model),
                ("JUDGE_API_KEY", relay.placeholder),
                ("JUDGE_BASE_URL", relay.openai_base_url),
                ("JUDGE_MODEL", judge_model),
                ("JUDGE_VOTES", str(votes)),
            ),
            extra_comparability_reasons=tuple(extra_reasons),
            extra_result_fields=(
                ("judge_model", judge_model),
                ("judge_votes", votes),
                ("dataset_dir_override", local_dir),
            ),
            seed_name="swe_atlas_qna",
            progress_label="SWE_ATLAS_QNA",
            clear_prebuilt_entrypoint=True,
        )
        result = _tb.run_harbor_suite(
            spec, model_name, base_url,
            concurrency=concurrency, enable_thinking=enable_thinking, **kwargs)
    finally:
        relay.stop()

    return _tb.finalize_judge_relay_result(
        result, relay.record(), suite_name="swe_atlas_qna", docs_url=DOCS_URL
    )


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the shards of one swe_atlas_qna run (`gbench --merge`)."""
    return _tb.merge_harbor_shards(
        results,
        suite_name="swe_atlas_qna",
        full_task_count=FULL_TASK_COUNT,
        default_trials=SWE_ATLAS_QNA_TRIALS,
    )
