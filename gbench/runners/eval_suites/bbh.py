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

"""BIG-Bench Hard (BBH) 27-subtask raw completion suite.

Evaluates all 27 BBH subtasks from lukaemon/bbh over /v1/completions without a chat template,
using 3-shot direct exemplars per subtask (with held-out test rows) and exact-match scoring
averaged across subtasks (macro accuracy) alongside pooled accuracy.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_BBH_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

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
    merge_own_loop_shards,
    shard_label,
)
from .sampling import stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/bbh.md"

DATASET_ID = "lukaemon/bbh"
DATASET_REVISION = "982bb89fd79532a8ac676a61fc42eb1aeec63f99"
DEFAULT_N_SHOT = 3
DEFAULT_MAX_TOKENS = 256
STOP_SEQUENCES = ("\nQ:", "\n\nQ:")

BBH_SUBTASKS = (
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
)


def extract_bbh_answer(text: str) -> str:
    """Extract the final answer from a direct or CoT BBH completion."""
    s = str(text or "").strip()
    m = re.search(r"the answer is\s+([^\n.]+)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    first_line = s.splitlines()[0].strip() if s else ""
    return first_line.rstrip(".")


def _load_bbh_samples(
    limit: Optional[int] = None,
    n_shot: int = DEFAULT_N_SHOT,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset
        for task in BBH_SUBTASKS:
            ds = list(load_dataset(DATASET_ID, task, split="test", revision=DATASET_REVISION))
            shots = ds[:n_shot] if n_shot > 0 and len(ds) > n_shot else []
            eval_rows = ds[len(shots):]
            prefix = "".join(
                f"Q: {str(ex['input']).strip()}\nA: {str(ex['target']).strip()}\n\n"
                for ex in shots
            )
            for idx, item in enumerate(eval_rows):
                rows.append({
                    "subtask": task,
                    "row_idx": idx,
                    "prompt": f"{prefix}Q: {str(item['input']).strip()}\nA:",
                    "gold": str(item["target"]).strip(),
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for bbh: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for bbh returned no valid rows")

    rows, _ = apply_shard(rows, "bbh")
    rows = stratified_sample(rows, limit, lambda r: r["subtask"], seed="bbh")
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
                "bbh",
                f"BBH requires /v1/completions text generation. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def _macro_accuracy(category_accuracy: Dict[str, Dict[str, Any]]) -> Optional[float]:
    """The mean of the subtasks' (rounded) accuracies."""
    if not category_accuracy:
        return None
    return round(sum(v["accuracy"] for v in category_accuracy.values()) / len(category_accuracy), 2)


def _noncanon_reasons(limit: Optional[int], total: int, failed: int) -> List[str]:
    """Why a result over `total` items, `failed` of them unscored, is not comparable."""
    reasons = []
    if limit:
        reasons.append(f"--eval-limit subset ({total} questions)")
    if failed:
        reasons.append(f"{failed} question(s) failed generation")
    return reasons


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of a sharded run (`gbench --merge`): the macro mean over the subtasks as
    the generic merge re-counts them, whose own accuracy is the pooled one."""
    merged = merge_own_loop_shards("bbh", results, _noncanon_reasons)
    macro_acc = _macro_accuracy(merged["category_accuracy"])
    merged["headline_metrics"] = {"macro_accuracy": macro_acc, "pooled_accuracy": merged["accuracy"]}
    merged["accuracy"] = macro_acc
    return merged


def run_bbh(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run BIG-Bench Hard 27-subtask raw completion evaluation."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)
    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)

    samples = _load_bbh_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("bbh", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: bbh evaluates raw base-model "
            "completions over /v1/completions without a chat template"
        )
        logger.warning("[bbh] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("bbh", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    cat_stats: Dict[str, Dict[str, int]] = {}
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        pred = extract_bbh_answer(res["text"] or "") if res["status"] == "OK" else None
        ok = res["status"] == "OK" and (pred or "").lower() == sample["gold"].lower()
        cat = sample["subtask"]
        trace = {
            "sample_idx": idx,
            "category": cat,
            "sample_key": sample_key({"subtask": cat, "row_idx": sample["row_idx"]}),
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
        st = cat_stats.setdefault(cat, {"correct": 0, "total": 0})
        st["total"] += 1
        if ok:
            st["correct"] += 1
            correct += 1

    total = len(samples)
    n_scored = total - failed
    category_accuracy = {
        c: {**s, "accuracy": round(s["correct"] / s["total"] * 100.0, 2)}
        for c, s in sorted(cat_stats.items())
    }
    macro_acc = _macro_accuracy(category_accuracy)
    pooled_acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = _noncanon_reasons(limit, total, failed)

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "bbh",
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
        "accuracy": macro_acc,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "category_accuracy": category_accuracy,
        "headline_metrics": {"macro_accuracy": macro_acc, "pooled_accuracy": pooled_acc},
        "n_shot": n_shot,
        "max_output_tokens": max_tokens,
        "scoring_mode": "raw_completion",
        "metric": f"macro_accuracy: {n_shot}-shot exact match averaged across 27 BBH subtasks",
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
