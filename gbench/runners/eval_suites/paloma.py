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

"""Paloma multi-domain pretraining bits-per-byte evaluation suite.

Evaluates tokenizer-independent bits-per-byte (BPB) across Paloma domains from allenai/paloma
(gated Hugging Face dataset requiring HF_TOKEN) using bounded rolling log-likelihood windows.


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_PALOMA_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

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
    ppl_metrics_of_traces,
    score_rolling_loglikelihood,
    shard_label,
)
from .sampling import stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Pretraining & Base-Model Evals"
DOCS_URL = "docs/evals/paloma.md"

DATASET_ID = "allenai/paloma"
DATASET_REVISION = "65cd6fc59dba021b21db414fa5e8d7765ffbe5e6"

#: Core Paloma validation domains covering web, code, academic, and books.
PALOMA_DOMAINS = (
    "c4_en",
    "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep",
    "mc4",
    "ptb",
    "redpajama",
    "wikitext_103",
)


def _load_paloma_samples(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load Paloma validation documents across domains; fail closed if HF_TOKEN is missing."""
    rows: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset
        for domain in PALOMA_DOMAINS:
            ds = load_dataset(
                DATASET_ID, domain, split="val", revision=DATASET_REVISION
            )
            for idx, item in enumerate(ds):
                text = str(item.get("text") or "").strip()
                if text:
                    rows.append({"domain": domain, "doc_idx": idx, "text": text})
    except Exception as e:
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "token" in msg.lower():
            raise infra_required(
                "paloma",
                f"{DATASET_ID} is a gated Hugging Face dataset. Accept the dataset terms at "
                f"https://huggingface.co/datasets/{DATASET_ID} and set HF_TOKEN before running "
                f"paloma ({msg}).",
                DOCS_URL,
            ) from e
        raise RuntimeError(f"Could not load dataset for paloma: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for paloma returned no documents")

    rows, _ = apply_shard(rows, "paloma")
    rows = stratified_sample(rows, limit, lambda r: r["domain"], seed="paloma")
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
            text = sample["text"]
            token_ids = enc.encode(text)
            res = await score_rolling_loglikelihood(
                session, url, model_name, token_ids, semaphore,
                window=window, stride=stride, prefix_token_id=prefix_id,
                temperature=temperature,
            )
            res["words"] = len(text.split())
            res["bytes"] = len(text.encode("utf-8"))
            return res

        first = await _one(samples[0])
        if first["status"] != "OK":
            raise infra_required(
                "paloma",
                f"Paloma requires /v1/completions with echo=true, max_tokens=0, logprobs=1. "
                f"The first document failed at {url}: {first['error']}",
                DOCS_URL,
            )
        rest = await asyncio.gather(*[_one(s) for s in samples[1:]])
    return [first, *rest]


def _domain_scores(
    traces: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Optional[float]]:
    """(per-domain scores, macro BPB: the mean of the domains' BPB) over the scored documents."""
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for t in traces:
        if t["status"] == "OK":
            by_domain.setdefault(t["category"], []).append(t)
    category_accuracy = {}
    domain_bpbs = []
    for dom, docs in sorted(by_domain.items()):
        dm = ppl_metrics_of_traces(docs)
        if dm["bpb"] is not None:
            domain_bpbs.append(dm["bpb"])
        category_accuracy[dom] = {
            "total": len(docs),
            "correct": len(docs),
            "accuracy": dm["bpb"],
            "bpb": dm["bpb"],
            "token_perplexity": dm["token_perplexity"],
        }
    macro_bpb = round(sum(domain_bpbs) / len(domain_bpbs), 6) if domain_bpbs else None
    return category_accuracy, macro_bpb


def _headline_metrics(macro_bpb: Optional[float], metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "macro_bpb": macro_bpb,
        "micro_bpb": metrics["bpb"],
        "token_perplexity": metrics["token_perplexity"],
    }


def _noncanon_reasons(limit: Optional[int], total: int, failed: int) -> List[str]:
    """Why a result over `total` items, `failed` of them unscored, is not comparable."""
    reasons = []
    if limit:
        reasons.append(f"--eval-limit subset ({total} documents)")
    if failed:
        reasons.append(f"{failed} document(s) failed log-likelihood scoring")
    return reasons


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of a sharded run (`gbench --merge`): each domain is scored over the
    union's documents before the macro mean, never averaged over shards."""
    merged = merge_ppl_shards("paloma", results, _noncanon_reasons)
    merged["category_accuracy"], macro_bpb = _domain_scores(merged["sample_traces"])
    merged["accuracy"] = macro_bpb
    merged["headline_metrics"] = _headline_metrics(macro_bpb, merged["ppl_metrics"])
    return merged


def run_paloma(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 2,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Paloma multi-domain bits-per-byte evaluation."""
    tok_name = kwargs.get("tokenizer") or get_run_knob("tokenizer") or model_name
    enc = TokenEncoder(load_tokenizer(tok_name, "paloma", DOCS_URL))
    samples = _load_paloma_samples(limit=limit)
    eval_plan = eval_limit_plan("paloma", limit, len(samples))

    window = DEFAULT_PPL_WINDOW
    max_len = get_run_knob("max_model_len")
    if isinstance(max_len, int) and max_len > 1:
        window = min(window, max_len)
    stride = min(DEFAULT_PPL_STRIDE, max(1, window // 4))

    thinking_note = None
    if enable_thinking:
        thinking_note = (
            "--thinking was requested but not applied: Paloma is scored by raw "
            "log-likelihood over /v1/completions without generation"
        )
        logger.warning("[paloma] %s.", thinking_note)

    temperature, temperature_source = resolve_temperature("paloma", thinking=False)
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
        dom = sample["domain"]
        trace = {
            "sample_idx": idx,
            "category": dom,
            "sample_key": sample_key({"domain": dom, "doc_idx": sample["doc_idx"]}),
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
    category_accuracy, macro_bpb = _domain_scores(traces)
    status, status_reason, harness_kinds = own_loop_status(traces)
    noncanon = _noncanon_reasons(limit, len(samples), failed)

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "paloma",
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
        "accuracy": macro_bpb if n_scored else None,
        "higher_is_better": False,
        **({"accuracy_withheld_reason": status_reason} if not n_scored else {}),
        "effective_n": n_scored,
        "category_accuracy": category_accuracy,
        "headline_metrics": _headline_metrics(macro_bpb, metrics),
        "ppl_metrics": metrics,
        "scoring_mode": "rolling_loglikelihood",
        "metric": "macro_bpb across Paloma domains (bits per byte, lower is better)",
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
