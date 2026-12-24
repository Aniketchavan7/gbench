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

"""BoolQ yes/no reading comprehension log-likelihood suite.

Follows lm-evaluation-harness boolq on aps/super_glue (boolq, validation split, 3,270 questions):
formats '{passage}\\nQuestion: {question}?\\nAnswer:' and compares log-likelihood of ' no' vs
' yes' via /v1/completions (using the fast 1-token next-token path when supported).
SuperGLUE's passages start with the title of their Wikipedia page
('{title} -- '). google/boolq has the same rows without the titles.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_BOOLQ_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .base import (
    apply_shard,
    finalize_shard_fields,
    get_run_knob,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    DEFAULT_ECHO_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT_S,
    TokenEncoder,
    load_tokenizer,
    score_multiple_choice,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/boolq.md"

DATASET_ID = "aps/super_glue"
DATASET_CONFIG = "boolq"
DATASET_REVISION = "3de24cf8022e94f4ee4b9d55a6f539891524d646"
DEFAULT_N_SHOT = 0
_CHOICES = ("no", "yes")


def _load_fewshot_prefix(n_shot: int) -> str:
    if n_shot <= 0:
        return ""
    from datasets import load_dataset
    train = load_dataset(
        DATASET_ID, DATASET_CONFIG, split="train", revision=DATASET_REVISION
    )
    blocks = []
    for item in train:
        if len(blocks) >= n_shot:
            break
        ans = _CHOICES[int(item["label"])]
        blocks.append(f"{item['passage']}\nQuestion: {item['question']}?\nAnswer: {ans}\n\n")
    return "".join(blocks)


def _load_boolq_samples(
    limit: Optional[int] = None,
    n_shot: int = DEFAULT_N_SHOT,
) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(
            DATASET_ID, DATASET_CONFIG, split="validation", revision=DATASET_REVISION
        )
        rows = []
        for idx, item in enumerate(ds):
            rows.append({
                "row_idx": idx,
                "context": f"{item['passage']}\nQuestion: {item['question']}?\nAnswer:",
                "choices": list(_CHOICES),
                "gold": int(item["label"]),
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for boolq: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for boolq returned no valid rows")

    prefix = _load_fewshot_prefix(n_shot)
    if prefix:
        for r in rows:
            r["context"] = prefix + r["context"]

    rows, _ = apply_shard(rows, "boolq")
    rows = list(limit_dataset(rows, limit, None, seed="boolq"))
    return rows


async def _score_all(
    base_url: str,
    model_name: str,
    enc: TokenEncoder,
    samples: List[Dict[str, Any]],
    concurrency: int,
    temperature: float,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/completions"
    timeout = aiohttp.ClientTimeout(total=DEFAULT_REQUEST_TIMEOUT_S)
    sem = asyncio.Semaphore(max(1, concurrency))
    echo_sem = asyncio.Semaphore(max(1, min(concurrency, DEFAULT_ECHO_CONCURRENCY)))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _one(sample: Dict[str, Any]) -> Dict[str, Any]:
            return await score_multiple_choice(
                session, url, model_name, enc, sample["context"], sample["choices"],
                sem, delimiter=" ", temperature=temperature, echo_semaphore=echo_sem,
            )

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                "boolq",
                f"BoolQ requires /v1/completions log-probabilities. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_boolq(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 4,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run BoolQ log-likelihood evaluation."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)

    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "boolq", DOCS_URL))
    samples = _load_boolq_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("boolq", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: BoolQ is scored by continuation "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[boolq] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("boolq", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all(base_url, model_name, enc, samples, concurrency, temperature)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        is_ok = res["status"] == "OK" and res["pred_acc"] == sample["gold"]
        trace = {
            "sample_idx": idx,
            "category": "boolq",
            "sample_key": sample_key({"row_idx": sample["row_idx"]}),
            "prompt": sample["context"],
            "gold_answer": _CHOICES[sample["gold"]],
            "predicted": _CHOICES[res["pred_acc"]] if res["pred_acc"] is not None else None,
            "choice_loglikelihoods": res["loglikelihoods"],
            "is_correct": is_ok,
            "request": res.get("request"),
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if is_ok:
            correct += 1

    total = len(samples)
    n_scored = total - failed
    acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 3,270 questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed log-likelihood scoring")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "boolq",
        "eval_limit_plan": eval_plan,
        "model_name": model_name,
        "thinking": False,
        "thinking_requested": bool(enable_thinking),
        "thinking_applied": False,
        "total_questions": total,
        "correct_answers": correct,
        "failed_requests": failed,
        "scoring_excluded": failed,
        **({"request_harness_errors": harness_kinds} if harness_kinds else {}),
        "accuracy": acc,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "n_shot": n_shot,
        "scoring_mode": "loglikelihood",
        "metric": f"acc: {n_shot}-shot yes/no log-likelihood (lm-eval boolq)",
        "temperature": temperature,
        "temperature_source": temperature_source,
        "tokenizer": tok_name,
        "bos_prepended": enc.bos_prepended,
        "leaderboard_comparable": not noncanon,
        "sample_traces": traces,
        "status": status,
        "status_reason": status_reason,
        "duration_s": round(time.time() - start, 2),
    }
    if thinking_note:
        result["thinking_not_applied_reason"] = thinking_note
    if noncanon:
        result["leaderboard_comparable_reason"] = "; ".join(noncanon)
    return finalize_shard_fields(record_shard(result, shard_label()))
