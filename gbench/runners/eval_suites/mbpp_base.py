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

"""MBPP Base 3-shot raw completion suite.

Evaluates evalplus/mbppplus (test split, 378 tasks) over /v1/completions without a chat template
using 3-shot Python docstring + assertion exemplars and sandboxed unit-test execution.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_MBPP_BASE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from .sandbox import run_sandboxed, sandbox_skip_reason
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/mbpp_base.md"

DATASET_ID = "evalplus/mbppplus"
DATASET_REVISION = "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
DEFAULT_MAX_TOKENS = 512
EXEC_TIMEOUT_S = 10
STOP_SEQUENCES = ("\n[DONE]", "\n# ", '\n"""', "\nassert ")

_MBPP_3SHOT_PREFIX = (
    '"""Write a function to find the similar elements from the given two tuple lists.\n'
    'assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))\n"""\n'
    'def similar_elements(test_tup1, test_tup2):\n'
    '    return tuple(set(test_tup1) & set(test_tup2))\n'
    '[DONE]\n\n'
    '"""Write a python function to identify non-prime numbers.\n'
    'assert is_not_prime(2) == False\n"""\n'
    'import math\n'
    'def is_not_prime(n):\n'
    '    if n < 2:\n'
    '        return True\n'
    '    for i in range(2, int(math.sqrt(n)) + 1):\n'
    '        if n % i == 0:\n'
    '            return True\n'
    '    return False\n'
    '[DONE]\n\n'
    '"""Write a function to find the n largest integers from a given list of numbers.\n'
    'assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 3) == [85, 75, 65]\n"""\n'
    'import heapq as hq\n'
    'def heap_queue_largest(nums, n):\n'
    '    return hq.nlargest(n, nums)\n'
    '[DONE]\n\n'
)


def _format_mbpp_prompt(prompt_text: str, test_list: List[str]) -> str:
    first_assert = test_list[0].strip() if test_list else ""
    body = f'"""{prompt_text.strip()}\n{first_assert}\n"""\n'
    return _MBPP_3SHOT_PREFIX + body


def _execute_mbpp_test(
    completion: str,
    test_imports: List[str],
    test_list: List[str],
) -> Tuple[bool, Optional[str]]:
    imports = "\n".join(str(x) for x in test_imports if str(x).strip())
    tests = "\n".join(str(x) for x in test_list if str(x).strip())
    program = f"{imports}\n{completion}\n\n{tests}\n"
    with tempfile.TemporaryDirectory(prefix="gbench_mbpp_base_") as tmp:
        script = Path(tmp) / "run_test.py"
        script.write_text(program, encoding="utf-8")
        try:
            proc = run_sandboxed(
                [sys.executable, str(script)],
                writable=[tmp],
                timeout=EXEC_TIMEOUT_S,
            )
        except Exception as e:
            return False, str(e)
        if proc.returncode == 0:
            return True, None
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
        return False, err


def _load_mbpp_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
        rows = []
        for idx, item in enumerate(ds):
            test_list = list(item.get("test_list") or [])
            rows.append({
                "row_idx": idx,
                "task_id": str(item.get("task_id") or idx),
                "prompt": _format_mbpp_prompt(str(item.get("prompt") or ""), test_list),
                "test_imports": list(item.get("test_imports") or []),
                "test_list": test_list,
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for mbpp_base: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for mbpp_base returned no valid tasks")

    rows, _ = apply_shard(rows, "mbpp_base")
    rows = list(limit_dataset(rows, limit, None, seed="mbpp_base"))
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
                "mbpp_base",
                f"mbpp_base requires /v1/completions text generation. "
                f"The first task failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def run_mbpp_base(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run MBPP Base 3-shot raw completion pass@1 evaluation."""
    skip = sandbox_skip_reason()
    if skip:
        raise infra_required("mbpp_base", skip, DOCS_URL)

    max_tokens = int(kwargs.get("max_output_tokens") or DEFAULT_MAX_TOKENS)
    samples = _load_mbpp_samples(limit=limit)
    eval_plan = eval_limit_plan("mbpp_base", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: mbpp_base evaluates raw "
            "code completions over /v1/completions without a chat template"
        )
        logger.warning("[mbpp_base] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("mbpp_base", thinking=False)
    start = time.time()
    outputs = asyncio.run(
        _run_all(base_url, model_name, samples, concurrency, temperature, max_tokens)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, outputs)):
        if res["status"] != "OK":
            passed, exec_err = False, res["error"]
        else:
            passed, exec_err = _execute_mbpp_test(
                res["text"] or "", sample["test_imports"], sample["test_list"]
            )
        trace = {
            "sample_idx": idx,
            "category": "mbpp_base",
            "task_id": sample["task_id"],
            "sample_key": sample_key({"task_id": sample["task_id"]}),
            "prompt": sample["prompt"],
            "response_text": res["text"],
            "is_correct": passed,
            "exec_error": exec_err,
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        if passed:
            correct += 1

    total = len(samples)
    n_scored = total - failed
    acc = round(correct / n_scored * 100.0, 2) if n_scored else None
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = []
    if limit:
        noncanon.append(f"--eval-limit subset ({total} of 378 tasks)")
    if failed:
        noncanon.append(f"{failed} task(s) failed generation")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "mbpp_base",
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
        "max_output_tokens": max_tokens,
        "scoring_mode": "raw_completion",
        "metric": "pass@1: 3-shot sandboxed execution of raw /v1/completions on MBPP+",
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
