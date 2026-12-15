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

"""LibriSpeech ASR evaluation suite (test-clean and test-other).

Evaluates automatic speech recognition on `openslr/librispeech_asr` (`clean`
and `other` configs, `test` split) using standard normalized corpus WER (%).
Lower is better (`higher_is_better=False`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_LIBRISPEECH_ASR_TEMPERATURE).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    corpus_wer_pct,
    normalize_asr_text,
    probe_audio_capability,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import allocate_limit, presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/librispeech_asr.md"

DATASET_ID = "openslr/librispeech_asr"
SPLITS = ("clean", "other")

OFFICIAL_SAMPLING = OfficialSampling(
    reference="openslr/librispeech_asr (test-clean, test-other)",
    send_temperature=False,
    send_max_tokens=False,
)

TRANSCRIBE_PROMPT = (
    "Transcribe the speech in the audio verbatim. "
    "Output only the transcript with no commentary or formatting."
)


def _load_librispeech_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]], Dict[str, int]]:
    from datasets import Audio, load_dataset

    by_split: Dict[str, List[Dict[str, Any]]] = {}
    for cfg_name in SPLITS:
        ds = load_dataset(DATASET_ID, cfg_name, split="test")
        ds = ds.cast_column("audio", Audio(decode=False))
        rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(ds):
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            rows.append({
                "row_idx": idx,
                "split": cfg_name,
                "sample_id": str(item.get("id") or f"{cfg_name}_{idx}"),
                "text": text,
                "audio": item["audio"],
            })
        by_split[cfg_name] = rows

    if limit is not None and limit > 0:
        counts = {k: len(v) for k, v in by_split.items()}
        shares = allocate_limit(limit, list(SPLITS), available=counts, seed="librispeech_asr")
    else:
        shares = {k: len(v) for k, v in by_split.items()}

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    per_setting: Dict[str, int] = {}
    for cfg_name in SPLITS:
        rows = by_split[cfg_name]
        rows, _ = apply_shard(rows, eval_name=f"librispeech_asr:{cfg_name}")
        take = shares.get(cfg_name)
        if limit is not None and take is not None and take < len(rows):
            rows = stratified_sample(rows, take, key_fn=lambda r: r["split"], seed=f"libri_{cfg_name}")
        per_setting[f"test_{cfg_name}"] = len(rows)
        for row in rows:
            part = audio_input_part(row["audio"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        part,
                        {"type": "text", "text": TRANSCRIBE_PROMPT},
                    ],
                }
            ]
            meta = {
                "category": f"test_{cfg_name}",
                "split": cfg_name,
                "sample_id": row["sample_id"],
                "sample_key": f"{cfg_name}:{row['sample_id']}",
                "global_idx": row["row_idx"],
            }
            samples.append((messages, row["text"], meta))

    return samples, per_setting


def _score_utterance(response_text: str, gold_text: str) -> bool:
    """Exact normalized match flag per utterance (headline uses corpus WER)."""
    return normalize_asr_text(response_text) == normalize_asr_text(gold_text)


def run_librispeech_asr(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run LibriSpeech ASR (test-clean and test-other) and score corpus WER (%)."""
    ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            reason,
            higher_is_better=False,
            metric="wer_pct",
        )

    try:
        samples, per_setting = _load_librispeech_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            str(exc),
            higher_is_better=False,
            metric="wer_pct",
        )

    if not samples:
        return audio_infra_required_result(
            "librispeech_asr",
            PILLAR,
            "LibriSpeech dataset yielded 0 samples.",
            higher_is_better=False,
            metric="wer_pct",
        )

    eval_plan = eval_limit_plan(
        "librispeech_asr",
        limit,
        len(samples),
        per_setting=per_setting,
        attempts=base_attempts(kwargs),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="librispeech_asr",
        model_name=model_name,
        base_url=base_url,
        samples=presharded_for_base(samples),
        eval_fn=_score_utterance,
        concurrency=concurrency,
        official_sampling=OFFICIAL_SAMPLING,
        thinking=bool(kwargs.get("enable_thinking", False)),
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    res["eval_limit_plan"] = eval_plan

    traces = res.get("sample_traces") or []
    split_pairs: Dict[str, Tuple[List[str], List[str]]] = {
        "clean": ([], []),
        "other": ([], []),
    }
    for t in traces:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        cat = str(t.get("category") or (t.get("meta") or {}).get("split") or "test_clean")
        sp = cat.removeprefix("test_")
        if sp not in split_pairs:
            split_pairs[sp] = ([], [])
        split_pairs[sp][0].append(str(t.get("gold_answer") or ""))
        split_pairs[sp][1].append(str(t.get("response_text") or ""))

    headline: Dict[str, float] = {}
    split_wers: List[float] = []
    for sp in SPLITS:
        refs, hyps = split_pairs[sp]
        if refs:
            wer = corpus_wer_pct(refs, hyps)
            headline[f"test_{sp}_wer_pct"] = wer
            split_wers.append(wer)

    avg_wer = round(sum(split_wers) / len(split_wers), 4) if split_wers else None
    headline["avg_wer_pct"] = avg_wer if avg_wer is not None else 0.0
    res["accuracy"] = avg_wer
    res["higher_is_better"] = False
    res["metric"] = "wer_pct"
    res["headline_metrics"] = headline
    return res
