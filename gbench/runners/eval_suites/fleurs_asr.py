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

"""FLEURS multilingual ASR evaluation suite.

Evaluates multilingual speech recognition on `google/fleurs` (`test` split)
across a default set of 10 languages spanning Latin, CJK, Devanagari, and
Arabic scripts (configurable via `GBENCH_FLEURS_LANGS`). Uses CER (%) for
CJK/Thai/Lao languages and WER (%) for space-delimited languages, reported as
the macro average across languages (`higher_is_better=False`).

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_FLEURS_ASR_TEMPERATURE).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .audio_common import (
    CER_LANGUAGES,
    AudioPrerequisiteError,
    audio_infra_required_result,
    audio_input_part,
    corpus_cer_pct,
    corpus_wer_pct,
    normalize_asr_text,
    probe_audio_capability,
)
from .base import OfficialSampling, apply_shard, is_scored, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import allocate_limit, presharded_for_base, stratified_sample

logger = logging.getLogger(__name__)

PILLAR = "Audio & Speech Understanding"
DOCS_URL = "docs/evals/fleurs_asr.md"

DATASET_ID = "google/fleurs"
DEFAULT_FLEURS_LANGS = (
    "en_us",
    "es_419",
    "fr_fr",
    "de_de",
    "pt_br",
    "cmn_hans_cn",
    "ja_jp",
    "ko_kr",
    "hi_in",
    "ar_eg",
)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="google/fleurs (Conneau et al., 2022)",
    send_temperature=False,
    send_max_tokens=False,
)


def _selected_langs() -> List[str]:
    raw = os.environ.get("GBENCH_FLEURS_LANGS", "").strip()
    if not raw:
        return list(DEFAULT_FLEURS_LANGS)
    langs = [x.strip().lower() for x in raw.split(",") if x.strip()]
    return langs or list(DEFAULT_FLEURS_LANGS)


def _load_fleurs_samples(
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]], Dict[str, int]]:
    from datasets import Audio, load_dataset

    langs = _selected_langs()
    by_lang: Dict[str, List[Dict[str, Any]]] = {}
    for lang in langs:
        ds = load_dataset(DATASET_ID, lang, split="test")
        ds = ds.cast_column("audio", Audio(decode=False))
        rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(ds):
            text = str(item.get("raw_transcription") or item.get("transcription") or "").strip()
            if not text:
                continue
            rows.append({
                "row_idx": idx,
                "lang": lang,
                "sample_id": str(item.get("id") or f"{lang}_{idx}"),
                "text": text,
                "audio": item["audio"],
            })
        by_lang[lang] = rows

    if limit is not None and limit > 0:
        shares = allocate_limit(
            limit,
            langs,
            available={k: len(v) for k, v in by_lang.items()},
            seed="fleurs_asr",
        )
    else:
        shares = {k: len(v) for k, v in by_lang.items()}

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    per_setting: Dict[str, int] = {}
    for lang in langs:
        rows, _ = apply_shard(by_lang[lang], eval_name=f"fleurs_asr:{lang}")
        take = shares.get(lang)
        if limit is not None and take is not None and take < len(rows):
            rows = stratified_sample(rows, take, key_fn=lambda r: r["lang"], seed=f"fleurs_{lang}")
        per_setting[lang] = len(rows)
        prompt_text = (
            f"Transcribe the spoken audio in language code '{lang}' verbatim. "
            "Output only the transcript."
        )
        for row in rows:
            part = audio_input_part(row["audio"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        part,
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            meta = {
                "category": lang,
                "lang": lang,
                "sample_id": row["sample_id"],
                "sample_key": f"{lang}:{row['sample_id']}",
                "global_idx": row["row_idx"],
            }
            samples.append((messages, row["text"], meta))

    return samples, per_setting


def _score_utterance(response_text: str, gold_text: str) -> bool:
    return normalize_asr_text(response_text) == normalize_asr_text(gold_text)


def run_fleurs_asr(
    model_name: str,
    base_url: str,
    concurrency: int = 8,
    limit: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run FLEURS multilingual ASR and report macro-averaged WER/CER (%)."""
    ok, reason = probe_audio_capability(base_url, model_name)
    if not ok:
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            reason,
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    try:
        samples, per_setting = _load_fleurs_samples(limit=limit)
    except AudioPrerequisiteError as exc:
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            str(exc),
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    if not samples:
        return audio_infra_required_result(
            "fleurs_asr",
            PILLAR,
            "FLEURS dataset yielded 0 samples.",
            higher_is_better=False,
            metric="wer_cer_pct",
        )

    eval_plan = eval_limit_plan(
        "fleurs_asr",
        limit,
        len(samples),
        per_setting=per_setting,
        attempts=base_attempts(kwargs),
        unit="generations",
    )
    res = run_eval_suite(
        eval_name="fleurs_asr",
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

    by_lang: Dict[str, Tuple[List[str], List[str]]] = {}
    for t in res.get("sample_traces") or []:
        if not is_scored(t) or t.get("response_text") is None:
            continue
        lang = str(t.get("category") or (t.get("meta") or {}).get("lang") or "en_us")
        by_lang.setdefault(lang, ([], []))
        by_lang[lang][0].append(str(t.get("gold_answer") or ""))
        by_lang[lang][1].append(str(t.get("response_text") or ""))

    headline: Dict[str, float] = {}
    lang_scores: List[float] = []
    for lang, (refs, hyps) in sorted(by_lang.items()):
        if not refs:
            continue
        if lang in CER_LANGUAGES:
            err = corpus_cer_pct(refs, hyps)
            headline[f"{lang}_cer_pct"] = err
        else:
            err = corpus_wer_pct(refs, hyps)
            headline[f"{lang}_wer_pct"] = err
        lang_scores.append(err)

    macro_err = round(sum(lang_scores) / len(lang_scores), 4) if lang_scores else None
    headline["macro_wer_cer_pct"] = macro_err if macro_err is not None else 0.0
    res["accuracy"] = macro_err
    res["higher_is_better"] = False
    res["metric"] = "wer_cer_pct"
    res["headline_metrics"] = headline
    return res
