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

"""WinoGrande partial-evaluation log-likelihood suite.

Follows lm-evaluation-harness winogrande on allenai/winogrande (winogrande_xl, validation split,
1,267 questions): replaces '_' with option1 and option2 separately, computes the log-likelihood
of the common suffix after '_' given each prefix via /v1/completions, and selects the higher one.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_WINOGRANDE_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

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
    RequestFailed,
    TokenEncoder,
    load_tokenizer,
    score_continuation_echo,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/winogrande.md"

DATASET_ID = "allenai/winogrande"
DATASET_CONFIG = "winogrande_xl"
DATASET_REVISION = "01e74176c63542e6b0bcb004dcdea22d94fb67b5"
DEFAULT_N_SHOT = 0


def _load_fewshot_prefix(n_shot: int) -> str:
    if n_shot <= 0:
        return ""
    from datasets import load_dataset
    train = load_dataset(DATASET_ID, DATASET_CONFIG, split="train", revision=DATASET_REVISION)
    blocks = []
    for item in train:
        if len(blocks) >= n_shot:
            break
        sent = str(item.get("sentence") or "")
        ans = str(item.get("answer") or "").strip()
        if "_" not in sent or ans not in {"1", "2"}:
            continue
        chosen = str(item["option1"] if ans == "1" else item["option2"])
        cut = sent.index("_")
        blocks.append(f"{sent[:cut]}{chosen} {sent[cut + 1:].strip()}\n\n")
    return "".join(blocks)


def _load_winogrande_samples(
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
            sent = str(item.get("sentence") or "")
            ans = str(item.get("answer") or "").strip()
            if "_" not in sent or ans not in {"1", "2"}:
                continue
            cut = sent.index("_")
            rows.append({
                "row_idx": idx,
                "context_1": sent[:cut] + str(item["option1"]),
                "context_2": sent[:cut] + str(item["option2"]),
                "continuation": " " + sent[cut + 1:].strip(),
                "gold": 0 if ans == "1" else 1,
            })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for winogrande: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for winogrande returned no valid rows")

    prefix = _load_fewshot_prefix(n_shot)
    if prefix:
        for r in rows:
            r["context_1"] = prefix + r["context_1"]
            r["context_2"] = prefix + r["context_2"]

    rows, _ = apply_shard(rows, "winogrande")
    rows = list(limit_dataset(rows, limit, None, seed="winogrande"))
    return rows


async def _score_one(
    session: Any,
    url: str,
    model_name: str,
    enc: TokenEncoder,
    sample: Dict[str, Any],
    semaphore: Any,
    temperature: float,
) -> Dict[str, Any]:
    p1 = enc.pair(sample["context_1"], sample["continuation"])
    p2 = enc.pair(sample["context_2"], sample["continuation"])
    try:
        ll1, ll2 = await asyncio.gather(
            score_continuation_echo(session, url, model_name, p1[0], p1[1], semaphore, temperature=temperature),
            score_continuation_echo(session, url, model_name, p2[0], p2[1], semaphore, temperature=temperature),
        )
    except (ValueError, RequestFailed) as e:
        return {"loglikelihoods": None, "pred": None, "status": "FAILED", "error": str(e)}
    lls = [float(ll1), float(ll2)]
    pred = 0 if lls[0] >= lls[1] else 1
    return {
        "loglikelihoods": [round(x, 6) for x in lls],
        "pred": pred,
        "status": "OK",
        "error": None,
    }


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
    sem = asyncio.Semaphore(max(1, min(concurrency, DEFAULT_ECHO_CONCURRENCY)))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        first = await _score_one(session, url, model_name, enc, samples[0], sem, temperature)
        if first["status"] != "OK":
            raise infra_required(
                "winogrande",
                f"WinoGrande requires /v1/completions with echo=true, max_tokens=0. "
                f"The first question failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[
            _score_one(session, url, model_name, enc, s, sem, temperature)
            for s in samples[1:]
        ])
    return [first, *rest]


def run_winogrande(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 2,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run WinoGrande partial-evaluation log-likelihood suite."""
    _ns = kwargs.get("eval_n_shot")
    if _ns is None:
        _ns = kwargs.get("n_shot")
    n_shot = DEFAULT_N_SHOT if _ns is None else int(_ns)

    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "winogrande", DOCS_URL))
    samples = _load_winogrande_samples(limit=limit, n_shot=n_shot)
    eval_plan = eval_limit_plan("winogrande", limit, len(samples))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: WinoGrande is scored by suffix "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[winogrande] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("winogrande", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all(base_url, model_name, enc, samples, concurrency, temperature)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    correct = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        is_ok = res["status"] == "OK" and res["pred"] == sample["gold"]
        trace = {
            "sample_idx": idx,
            "category": "winogrande_xl",
            "sample_key": sample_key({"row_idx": sample["row_idx"]}),
            "gold_answer": sample["gold"],
            "predicted": res["pred"],
            "choice_loglikelihoods": res["loglikelihoods"],
            "is_correct": is_ok,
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
        noncanon.append(f"--eval-limit subset ({total} of 1,267 questions)")
    if failed:
        noncanon.append(f"{failed} question(s) failed log-likelihood scoring")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "winogrande",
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
        "metric": f"acc: {n_shot}-shot partial-evaluation suffix log-likelihood (lm-eval winogrande)",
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
