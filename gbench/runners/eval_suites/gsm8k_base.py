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

"""GSM8K 8-shot base-model raw completion suite.

Evaluates openai/gsm8k (main, test split, 1,319 questions) over /v1/completions without a chat
template using 8-shot 'Question: ...\\nAnswer: ... #### <number>' exemplars, greedy decoding,
and exact numeric match on the final answer.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_GSM8K_BASE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import re
import time
from typing import Any, Dict, List, Optional

from .base import (
    apply_shard,
    finalize_shard_fields,
    record_shard,
    resolve_temperature,
    sample_key,
)
from .limit_plan import eval_limit_plan
from .loglikelihood_common import (
    completion_timeout_s,
    generate_raw_completion,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/gsm8k_base.md"

DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
DEFAULT_N_SHOT = 8
DEFAULT_MAX_TOKENS = 512
STOP_SEQUENCES = ("\nQuestion:", "\n\nQuestion:", "Question:")

_HASH_NUM_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_ANY_NUM_RE = re.compile(r"-?[\d,]+(?:\.\d+)?")


def extract_gsm8k_number(text: str) -> Optional[str]:
    """Extract the canonical #### number, falling back to the last number in the completion."""
    s = str(text or "")
    m = _HASH_NUM_RE.search(s)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = _ANY_NUM_RE.findall(s)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def _numeric_equal(pred: Optional[str], gold: Optional[str]) -> bool:
    if pred is None or gold is None:
        return False
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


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
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if q and a:
            blocks.append(f"Question: {q}\nAnswer: {a}\n\n")
    return "".join(blocks)


def _load_gsm8k_base_samples(
    limit: Optional[int] = None,
    n_shot: int = DEFAULT_N_SHOT,
) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(
            DATASET_ID, DATASET_CONFIG, split="test", revision=DATASET_REVISION
        )
        rows = []
        for idx, item in enumerate(ds):
            q = str(item.get("question") or "").strip()
            gold = extract_gsm8k_number(str(item.get("answer") or ""))
            if q and gold is not None:
                rows.append({
                    "row_idx": idx,
                    "prompt": f"Question: {q}\nAnswer:",
                    "gold": gold,
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for gsm8k_base: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for gsm8k_base returned no valid rows")

    prefix = _load_fewshot_prefix(n_shot)
    if prefix:
        for r in rows:
            r["prompt"] = prefix + r["prompt"]

    rows, _ = apply_shard(rows, "gsm8k_base")
    rows = list(limit_dataset(rows, limit, None, seed="gsm8k_base"))
    return rows


async def _run_all(
    base_url: str,
    model_name: str,
    samples: List[Dict[str, Any]],
    concurrency: int,
    temperature: float,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/completions"
    timeout = aiohttp.ClientTimeout(total=completion_timeout_s(max_tokens))
    sem = asyncio.Semaphore(max(1, concurrency))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _one(sample: Dict[str, Any]) -> Dict[str, Any]:
            return await generate_raw_completion(
                session, url, model_name, sample["prompt"], sem,
                max_tokens=max_tokens, temperature=temperature, stop=STOP_SEQUENCES,
            )

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                "gsm8k_base",
                f"gsm8k_base requires /v1/completions text generation. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_gsm8k_base(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run GSM8K 8-shot base-model raw completion evaluation."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)
    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)

    samples = _load_gsm8k_base_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("gsm8k_base", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: gsm8k_base evaluates raw base-model "
            "completions over /v1/completions without a chat template"
        )
        logger.warning("[gsm8k_base] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("gsm8k_base", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        pred = extract_gsm8k_number(res["text"] or "") if res["status"] == "OK" else None
        ok = res["status"] == "OK" and _numeric_equal(pred, sample["gold"])
        trace = {
            "sample_idx": idx,
            "category": "gsm8k_base",
            "sample_key": sample_key({"row_idx": sample["row_idx"]}),
            "prompt": sample["prompt"],
            "gold_answer": sample["gold"],
            "response_text": res["text"],
            "predicted": pred,
            "is_correct": ok,
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if ok:
            correct += 1

    total = len(samples)
    n_scored = total - failed
    acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 1,319 questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed generation")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "gsm8k_base",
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
        "max_output_tokens": max_tokens,
        "scoring_mode": "raw_completion",
        "metric": f"exact_match: {n_shot}-shot raw completion on GSM8K test split",
        "temperature": temperature,
        "temperature_source": temperature_source,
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
