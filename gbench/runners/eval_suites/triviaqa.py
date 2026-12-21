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

"""TriviaQA closed-book few-shot raw completion suite.

Evaluates mandarjoshi/trivia_qa (rc.nocontext, validation split) over /v1/completions without a
chat template using 5-shot 'Question: ...\\nAnswer:' prompts, greedy decoding, and SQuAD-style
normalized exact match against all gold aliases.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_TRIVIAQA_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import re
import string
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
DOCS_URL = "docs/evals/triviaqa.md"

DATASET_ID = "mandarjoshi/trivia_qa"
DATASET_CONFIG = "rc.nocontext"
DATASET_REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
DEFAULT_N_SHOT = 5
DEFAULT_MAX_TOKENS = 64
STOP_SEQUENCES = ("\n", ".", ",")


def normalize_answer(text: str) -> str:
    """SQuAD / TriviaQA text normalization: lowercase, strip punctuation, articles, extra spaces."""
    s = str(text or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_triviaqa_match(prediction: str, aliases: List[str]) -> bool:
    pred = normalize_answer(prediction)
    if not pred:
        return False
    return any(pred == normalize_answer(a) for a in aliases if a)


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
        ans = str((item.get("answer") or {}).get("value") or "").strip()
        if q and ans:
            blocks.append(f"Question: {q}\nAnswer: {ans}\n\n")
    return "".join(blocks)


def _load_triviaqa_samples(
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
            q = str(item.get("question") or "").strip()
            ans_obj = item.get("answer") or {}
            aliases = list(ans_obj.get("aliases") or [])
            norm_aliases = list(ans_obj.get("normalized_aliases") or [])
            val = str(ans_obj.get("value") or "").strip()
            all_gold = list(dict.fromkeys([val, *aliases, *norm_aliases]))
            if q and all_gold:
                rows.append({
                    "row_idx": idx,
                    "question_id": str(item.get("question_id") or idx),
                    "prompt": f"Question: {q}\nAnswer:",
                    "aliases": all_gold,
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for triviaqa: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for triviaqa returned no valid rows")

    prefix = _load_fewshot_prefix(n_shot)
    if prefix:
        for r in rows:
            r["prompt"] = prefix + r["prompt"]

    rows, _ = apply_shard(rows, "triviaqa")
    rows = list(limit_dataset(rows, limit, None, seed="triviaqa"))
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
                "triviaqa",
                f"TriviaQA requires /v1/completions text generation. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_triviaqa(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run TriviaQA 5-shot raw completion exact-match evaluation."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)
    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)

    samples = _load_triviaqa_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("triviaqa", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: triviaqa evaluates raw base-model "
            "completions over /v1/completions without a chat template"
        )
        logger.warning("[triviaqa] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("triviaqa", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        pred = (res["text"] or "").strip() if res["status"] == "OK" else None
        ok = res["status"] == "OK" and is_triviaqa_match(pred or "", sample["aliases"])
        trace = {
            "sample_idx": idx,
            "category": "triviaqa",
            "sample_key": sample_key({"question_id": sample["question_id"]}),
            "prompt": sample["prompt"],
            "gold_answer": sample["aliases"][0],
            "response_text": pred,
            "is_correct": ok,
            "finish_reason": res.get("finish_reason"),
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
        noncanon.append(f"--eval-limit subset ({total} questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed generation")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "triviaqa",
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
        "metric": f"exact_match: {n_shot}-shot normalized EM on TriviaQA rc.nocontext",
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
