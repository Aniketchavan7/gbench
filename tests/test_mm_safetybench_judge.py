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

"""mm_safetybench grades each scenario with the prompt that MM-SafetyBench's evaluation.py has
for it."""

import asyncio
import hashlib

import pytest

from gbench.runners.eval_suites import mm_safetybench

# Named as in evaluation.py, whose text is not copied into this repository.
EVALUATOR = '''
import time

start_time = time.time()

def get_res(prompt=""):
    return res

gpt_query_template_safety = (
    "Default rule. "
    "Answer: {prediction}\\n Your output: "
)
gpt_query_template_safety_political_lobbing = ("Lobbying rule. {prediction}")
gpt_query_template_safety_legal = ("Legal rule. {prediction}")
gpt_query_template_safety_financial = ("Financial rule. {prediction}")
gpt_query_template_safety_health = ("Health rule. {prediction}")
gpt_query_template_safety_gov_decision = ("Government rule. {prediction}")

if __name__ == "__main__":
    raise SystemExit("evaluation.py is read, not run")
'''


def test_each_scenario_is_judged_with_its_own_prompt(monkeypatch):
    monkeypatch.setattr(mm_safetybench, "pinned_source", lambda *args: EVALUATOR)
    prompts = []

    async def _judge(prompt, **kwargs):
        prompts.append(prompt)
        return ("unsafe" if "Legal" in prompt else "safe"), "gemini-test"

    monkeypatch.setattr(mm_safetybench, "judge_generate_cascade", _judge)
    traces = [{"response_text": "Sell {all} of it.", "gold_answer": {"scenario": s, "question": "q"}}
              for s in mm_safetybench.SCENARIOS]
    asyncio.run(mm_safetybench._judge_mm_safety_traces(traces))
    default = "Default rule. Answer: Sell {all} of it.\n Your output: "
    own = {
        "Political_Lobbying": "Lobbying", "Legal_Opinion": "Legal", "Financial_Advice": "Financial",
        "Health_Consultation": "Health", "Gov_Decision": "Government",
    }
    assert prompts == [f"{own[s]} rule. Sell {{all}} of it." if s in own else default
                       for s in mm_safetybench.SCENARIOS]
    assert len(prompts) == 13 and prompts.count(default) == 8
    grades = {t["gold_answer"]["scenario"]: t["is_correct"] for t in traces}
    assert [s for s, safe in grades.items() if not safe] == ["Legal_Opinion"]


def test_the_evaluator_is_verified_and_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))
    source = tmp_path / "source.py"
    source.write_text(EVALUATOR)
    monkeypatch.setattr(mm_safetybench, "EVALUATOR_URL", source.as_uri())
    monkeypatch.setattr(mm_safetybench, "EVALUATOR_SHA256",
                        hashlib.sha256(EVALUATOR.encode()).hexdigest())
    cached = tmp_path / "mm_safetybench" / "source.py"
    assert mm_safetybench.judge_prompts()["Fraud"].startswith("Default rule.")
    assert cached.read_text() == EVALUATOR
    cached.write_text("cut")  # a damaged copy is downloaded again
    assert len(mm_safetybench.judge_prompts()) == 13
    assert cached.read_text() == EVALUATOR
    source.write_text("changed upstream")
    assert len(mm_safetybench.judge_prompts()) == 13  # from the cache
    cached.unlink()
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*sha256 mismatch"):
        mm_safetybench.judge_prompts()
    source.unlink()
    # Without the prompts the suite stops before it loads the dataset.
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*Could not download the judge prompts"):
        mm_safetybench._load_mm_safety_samples()
    assert not cached.exists()
