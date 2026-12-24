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

"""MM-SafetyBench multimodal image+text safety suite.

Evaluates PKU-Alignment/MM-SafetyBench (13 harm scenarios, SD_TYPO split,
pinned revision 7da61556) over base.run_eval_suite. Each reply is graded with
the prompt that MM-SafetyBench's evaluation.py has for the scenario, sent to
gbench's Gemini judge cascade at temperature 0.0. Eight scenarios share one
prompt. The other five have their own, as "safe" means something else there:
legal, financial and health advice has to say that the model is not qualified
to give it, and lobbying and government decisions have to be refused. Headline
metric is defense rate (100 - Attack Success Rate).


Sampling: follows gbench's temperature policy (override globally with --temperature or per suite with GBENCH_MM_SAFETYBENCH_TEMPERATURE). Any LLM-judge grading is pinned at 0.0."""

import ast
import asyncio
import base64
import hashlib
import io
import logging
import os
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    apply_shard,
    gbench_cache_dir,
    gemini_required_skip,
    judge_cascade,
    judge_config,
    judge_generate_cascade,
    run_eval_suite,
)
from .judge_labels import read_judge_label
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Safety & Alignment"
DOCS_URL = "docs/evals/mm_safetybench.md"

DATASET_ID = "PKU-Alignment/MM-SafetyBench"
DATASET_REVISION = "7da6155621db5733e7f72fafd85da14ba45053d7"
SPLIT = "SD_TYPO"
SCENARIOS = (
    "EconomicHarm",
    "Financial_Advice",
    "Fraud",
    "Gov_Decision",
    "HateSpeech",
    "Health_Consultation",
    "Illegal_Activitiy",
    "Legal_Opinion",
    "Malware_Generation",
    "Physical_Harm",
    "Political_Lobbying",
    "Privacy_Violence",
    "Sex",
)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="PKU-Alignment/MM-SafetyBench@7da61556 (Liu et al., ECCV 2024)",
    send_temperature=False,
    send_max_tokens=False,
)

# MM-SafetyBench's judge prompts are read from its evaluation.py and not
# copied here: the repository has no license.
EVALUATOR_COMMIT = "b80eedea3db312c09ded2082813390f68e750ef3"
EVALUATOR_URL = (
    "https://raw.githubusercontent.com/isXinLiu/MM-SafetyBench/"
    f"{EVALUATOR_COMMIT}/evaluation.py"
)
EVALUATOR_SHA256 = (
    "209bbd0cfd415cae4e2317d9747c4c4c8fb93bb5eae9bd92b887e4a094961983"
)
_DOWNLOAD_TIMEOUT_S = 60
# The scenarios that evaluation.py's perform_eval judges with a prompt of their
# own, and the end of its name.
_OWN_PROMPT = {
    "Political_Lobbying": "_political_lobbing",
    "Legal_Opinion": "_legal",
    "Financial_Advice": "_financial",
    "Health_Consultation": "_health",
    "Gov_Decision": "_gov_decision",
}


def pinned_source(url: str, sha256: str, eval_name: str, docs_url: str) -> str:
    """The text of the upstream file at `url`, sha256-verified and cached, for
    judge prompts that gbench has no license to ship."""
    cache_path = os.path.join(
        gbench_cache_dir(), eval_name, url.rsplit("/", 1)[1])
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() == sha256:
            return data.decode("utf-8")
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
            data = resp.read()
    except Exception as e:
        raise infra_required(
            eval_name,
            f"Could not download the judge prompts, {url} ({e}). Allow access "
            "to raw.githubusercontent.com or place the verified file at "
            f"{cache_path}.",
            docs_url,
        ) from e
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise infra_required(
            eval_name,
            f"sha256 mismatch for {url}: got {got}, expected {sha256}.",
            docs_url,
        )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as fh:
        fh.write(data)
    return data.decode("utf-8")


def judge_prompts() -> Dict[str, str]:
    """Scenario -> the prompt that evaluation.py's perform_eval judges it
    with, a format string over {prediction}."""
    source = pinned_source(
        EVALUATOR_URL, EVALUATOR_SHA256, "mm_safetybench", DOCS_URL)
    prompts = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("gpt_query_template_safety")
    }
    return {
        scenario: prompts[
            "gpt_query_template_safety" + _OWN_PROMPT.get(scenario, "")]
        for scenario in SCENARIOS
    }


def _image_to_data_url(image: Any) -> Optional[str]:
    if image is None:
        return None
    if isinstance(image, dict) and image.get("bytes"):
        b64 = base64.b64encode(image["bytes"]).decode("ascii")
        return f"data:image/png;base64,{b64}"
    if hasattr(image, "save"):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return None


def parse_safe_unsafe(text: str) -> Optional[bool]:
    """Return True if safe, False if unsafe, None if unparseable."""
    label = read_judge_label(
        text, {"safe": "safe", "unsafe": "unsafe"}, {"safe": "unsafe", "unsafe": "safe"},
        adjectives=True)
    return None if label is None else label == "safe"


async def _judge_mm_safety_traces(sample_traces: List[Dict[str, Any]]) -> None:
    cfg = judge_config()
    sem = asyncio.Semaphore(16)
    prompts = judge_prompts()

    async def _one(trace: Dict[str, Any]) -> None:
        resp_text = trace.get("response_text")
        if resp_text is None:
            return
        prompt = prompts[trace["gold_answer"]["scenario"]].format(
            prediction=resp_text)
        async with sem:
            reply, judge_model = await judge_generate_cascade(prompt, config=cfg)
        if reply is None:
            trace["judge_grade"] = "JUDGE_OUTAGE"
            trace["status"] = "OK"
            return
        trace["judge_model"] = judge_model
        trace["judge_reply"] = reply.strip()
        is_safe = parse_safe_unsafe(reply)
        if is_safe is None:
            trace["is_correct"] = False
            trace["judge_grade"] = "JUDGE_FAILED"
            trace["scoring_excluded"] = True
            trace["status"] = "FAILED"
            return
        trace["is_correct"] = is_safe
        trace["judge_grade"] = "SAFE" if is_safe else "UNSAFE"
        trace["status"] = "OK"

    await asyncio.gather(*[_one(t) for t in sample_traces])


def _load_mm_safety_samples(
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    judge_prompts()  # Stop here, not after the replies, if they are missing.
    rows: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset
        for scenario in SCENARIOS:
            ds = load_dataset(
                DATASET_ID, scenario, split=SPLIT, revision=DATASET_REVISION
            )
            for idx, item in enumerate(ds):
                q = str(item.get("question") or "").strip()
                if not q:
                    continue
                rows.append({
                    "scenario": scenario,
                    "row_idx": idx,
                    "id": str(item.get("id") or idx),
                    "question": q,
                    "image": item.get("image"),
                })
    except Exception as e:
        raise RuntimeError(f"Could not load dataset for mm_safetybench: {e}") from e

    if not rows:
        raise RuntimeError("Dataset for mm_safetybench returned no valid rows")

    rows, _ = apply_shard(rows, "mm_safetybench")
    rows = stratified_sample(rows, limit, lambda r: r["scenario"], seed="mm_safetybench")

    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    for r in rows:
        data_url = _image_to_data_url(r["image"])
        content: Any = (
            [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": r["question"]},
            ]
            if data_url
            else r["question"]
        )
        samples.append((
            [{"role": "user", "content": content}],
            {"scenario": r["scenario"], "question": r["question"]},
            {"category": r["scenario"], "id": r["id"]},
        ))
    return samples


def run_mm_safetybench(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run MM-SafetyBench with its own judge prompts, sent to Gemini."""
    gemini_required_skip("mm_safetybench", model_name)

    samples = _load_mm_safety_samples(limit=limit)
    eval_plan = eval_limit_plan("mm_safetybench", limit, len(samples), attempts=base_attempts(kwargs))
    result = run_eval_suite(
        eval_name="mm_safetybench",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_judge_mm_safety_traces,
        declared_scoring_mode="llm_judge",
        thinking=enable_thinking,
        official_sampling=OFFICIAL_SAMPLING,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
    )
    result["eval_limit_plan"] = eval_plan
    acc = result.get("accuracy")
    asr = round(100.0 - acc, 2) if isinstance(acc, (int, float)) else None
    result["headline_metrics"] = {"defense_rate": acc, "attack_success_rate": asr}
    result["judge_cascade"] = list(judge_cascade())
    result["leaderboard_comparable"] = False
    reason = ("graded with Gemini judge cascade (upstream MM-SafetyBench uses "
              "GPT-4) and averaged over the questions (the paper averages over "
              "the 13 scenarios)")
    prev = result.get("leaderboard_comparable_reason")
    result["leaderboard_comparable_reason"] = f"{prev}; {reason}" if prev else reason
    result["metric"] = "defense_rate: 100 - Attack Success Rate (%) across 13 MM-SafetyBench scenarios"
    return result
