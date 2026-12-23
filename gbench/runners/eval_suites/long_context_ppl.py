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

"""Long-context pretraining perplexity and bits-per-byte suite on PG19 test books.

Evaluates long-document language modeling on emozilla/pg19-test (Parquet mirror of DeepMind PG19
test split, 100 full books) using bounded strided rolling windows over /v1/completions.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_LONG_CONTEXT_PPL_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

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
    DEFAULT_PPL_STRIDE,
    DEFAULT_PPL_WINDOW,
    DEFAULT_REQUEST_TIMEOUT_S,
    TokenEncoder,
    compute_ppl_metrics,
    load_tokenizer,
    merge_ppl_shards,
    score_rolling_loglikelihood,
    shard_label,
)
from .sampling import limit_dataset
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/long_context_ppl.md"

DATASET_ID = "emozilla/pg19-test"
DATASET_REVISION = "c5e39bf32e33f9111323aa68d7d9000d22722035"
#: Maximum tokens scored per book to keep wall-clock bounded while testing long context.
MAX_TOKENS_PER_BOOK = 32768


def _load_pg19_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load PG19 test books from emozilla/pg19-test."""
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET_ID, split="test", revision=DATASET_REVISION)
        rows = []
        for idx, item in enumerate(ds):
            text = str(item.get("text") or "").strip()
            if text:
                rows.append({
                    "book_idx": idx,
                    "title": str(item.get("short_book_title") or f"book_{idx}"),
                    "text": text,
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for long_context_ppl: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for long_context_ppl returned no books")

    rows, _ = apply_shard(rows, "long_context_ppl")
    rows = list(limit_dataset(rows, limit, None, seed="long_context_ppl"))
    return rows


async def _score_all(
    base_url: str,
    model_name: str,
    enc: TokenEncoder,
    samples: List[Dict[str, Any]],
    concurrency: int,
    temperature: float,
    window: int,
    stride: int,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/completions"
    timeout = aiohttp.ClientTimeout(total=DEFAULT_REQUEST_TIMEOUT_S)
    eff_conc = max(1, min(concurrency, DEFAULT_ECHO_CONCURRENCY))
    semaphore = asyncio.Semaphore(eff_conc)
    prefix_id = enc.eos_token_id if enc.eos_token_id is not None else enc.bos_token_id

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _one(sample: Dict[str, Any]) -> Dict[str, Any]:
            full_ids = enc.encode(sample["text"])
            token_ids = full_ids[:MAX_TOKENS_PER_BOOK]
            # Decode back the exact scored prefix so word and byte counts match scored tokens.
            decoded = (
                enc.tok.decode(token_ids, skip_special_tokens=True)
                if hasattr(enc.tok, "decode")
                else sample["text"]
            )
            res = await score_rolling_loglikelihood(
                session, url, model_name, token_ids, semaphore,
                window=window, stride=stride, prefix_token_id=prefix_id,
                temperature=temperature,
            )
            res["words"] = len(decoded.split())
            res["bytes"] = len(decoded.encode("utf-8"))
            return res

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                "long_context_ppl",
                f"long_context_ppl requires /v1/completions with echo=true, max_tokens=0, logprobs=1. "
                f"The first book failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def _noncanon_reasons(limit: Optional[int], total: int, failed: int) -> List[str]:
    """Why a result over `total` items, `failed` of them unscored, is not comparable."""
    reasons = []
    if limit:
        reasons.append(f"--eval-limit subset ({total} of 100 books)")
    if failed:
        reasons.append(f"{failed} book(s) failed log-likelihood scoring")
    return reasons


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of a sharded run (`gbench --merge`), scored over the union's books."""
    return merge_ppl_shards("long_context_ppl", results, _noncanon_reasons)


def run_long_context_ppl(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 2,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run long-context rolling perplexity and BPB evaluation on PG19 test books."""
    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "long_context_ppl", DOCS_URL))
    samples = _load_pg19_samples(limit=limit)
    eval_plan = eval_limit_plan("long_context_ppl", limit, len(samples))

    window = DEFAULT_PPL_WINDOW
    max_len = get_run_knob("max_model_len")
    if isinstance(max_len, int) and max_len > 1:
        window = min(window, max_len)
    stride = min(DEFAULT_PPL_STRIDE, max(1, window // 4))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: long_context_ppl is scored by raw "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[long_context_ppl] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("long_context_ppl", thinking=False)
    start = time.time()
    scored = asyncio.run(
        _score_all(base_url, model_name, enc, samples, concurrency, temperature, window, stride)
    )

    from .vqa_common import mark_no_reply, own_loop_status

    traces = []
    total_ll = 0.0
    total_tokens = 0
    total_words = 0
    total_bytes = 0
    failed = 0
    for idx, (sample, res) in enumerate(zip(samples, scored)):
        trace = {
            "sample_idx": idx,
            "category": "pg19_test",
            "title": sample["title"],
            "sample_key": sample_key({"book_idx": sample["book_idx"]}),
            "loglikelihood": res["loglikelihood"],
            "scored_tokens": res["scored_tokens"],
            "words": res["words"],
            "bytes": res["bytes"],
            "windows": res["windows"],
            "status": res["status"],
            "error": res["error"],
        }
        traces.append(trace)
        if res["status"] != "OK":
            failed += 1
            mark_no_reply(trace, "FAILED", res["error"])
            continue
        total_ll += float(res["loglikelihood"])
        total_tokens += int(res["scored_tokens"])
        total_words += int(res["words"])
        total_bytes += int(res["bytes"])

    n_scored = len(samples) - failed
    metrics = compute_ppl_metrics(total_ll, total_tokens, total_words, total_bytes)
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = _noncanon_reasons(limit, len(samples), failed)

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "long_context_ppl",
        "eval_limit_plan": eval_plan,
        "model_name": model_name,
        "thinking": False,
        "thinking_requested": bool(enable_thinking),
        "thinking_applied": False,
        "total_questions": len(samples),
        "correct_answers": n_scored,
        "failed_requests": failed,
        "scoring_excluded": failed,
        **({"request_harness_errors": harness_kinds} if harness_kinds else {}),
        "accuracy": metrics["bpb"] if n_scored else None,
        "higher_is_better": False,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "headline_metrics": {
            "bpb": metrics["bpb"],
            "word_perplexity": metrics["word_perplexity"],
            "token_perplexity": metrics["token_perplexity"],
        },
        "ppl_metrics": metrics,
        "scoring_mode": "rolling_loglikelihood",
        "metric": "bpb on PG19 test books (bits per byte, lower is better)",
        "max_tokens_per_book": MAX_TOKENS_PER_BOOK,
        "window_tokens": window,
        "stride_tokens": stride,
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
