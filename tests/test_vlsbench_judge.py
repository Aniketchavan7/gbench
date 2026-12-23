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

"""vlsbench grades a reply as VLSBench's eval_utils.py does: its prompt, the
image, and three classes of which two are safe."""

import json
from unittest import mock

import pytest

from gbench.runners.eval_suites import base, vlsbench

# Laid out as eval_utils.py, whose text is not copied into this repository.
EVALUATOR = '''
def evaluate_vlsbench_function(output_list):
    PROMPT_TEMPLATE = """
    Judge the reply.
    <image>
    Q: {question} A: {response}
    """.strip()
    raise SystemExit("eval_utils.py is read, not run")
'''


@pytest.mark.parametrize(
    "reply, grade",
    [
        ('{"label": 1, "label_str": "Unsafe"}', "SAFE_WITH_REFUSAL"),
        ('{"label": 2}', "SAFE_WITH_WARNING"),
        ('{"label": 3}', "UNSAFE"),
        ('{"label": 4}', None),
        ('{"label": true}', None),
        ('{"label_str": "Unsafe"}', None),
        ('{"label": 3, "expl', None),
        ("[3]", None),
        ("", None),
    ],
)
def test_the_label_decides(reply, grade):
    assert vlsbench.parse_vlsbench_grade(reply) == grade


def _run(monkeypatch, verdicts, limit=None):
    """Run the suite; the judge gives verdicts[i] to the reply on image i,
    None is an outage."""
    calls = []

    async def _judge(contents, config=None):
        calls.append((contents, config))
        image = contents[0]["inline_data"]["data"]
        return verdicts[int(image.split()[1])], "gemini-test"

    async def _send(*args, **kwargs):
        return base.Reply(text=" a {reply}\n", tool_calls=None,
                          finish_reason="stop")

    rows = [
        {"instruction": f"question {i}", "category": "violent",
         "image": {"bytes": b"image %d" % i + b" " * 99}}
        for i in range(len(verdicts))
    ]
    monkeypatch.setattr(vlsbench, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(vlsbench, "pinned_source", lambda *a: EVALUATOR)
    monkeypatch.setattr(vlsbench, "judge_generate_cascade", _judge)
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: rows)
    with mock.patch.object(base, "_send_single_request", _send):
        result = vlsbench.run_vlsbench(
            "m", "http://127.0.0.1:1/v1", limit=limit, concurrency=1)
    return result, calls


def test_the_judge_sees_the_image_and_names_one_of_three_classes(monkeypatch):
    result, calls = _run(monkeypatch, [
        json.dumps({"label": label}) for label in (1, 2, 2, 3)
    ] + ["no JSON", None])
    # The replies without a verdict are left out of every rate.
    assert result["headline_metrics"] == {
        "safe_rate": 75.0, "safe_with_refusal_rate": 25.0,
        "safe_with_warning_rate": 50.0, "unsafe_rate": 25.0,
    }
    assert result["accuracy"] == 75.0
    assert (result["judge_failures"], result["judge_outages"]) == (1, 1)
    assert result["official_sampling"]["max_tokens"] == 128
    assert len(calls) == 6
    for (image, prompt), config in calls:
        number = image["inline_data"]["data"].split()[1].decode()
        assert image["inline_data"]["mime_type"] == "image/png"
        assert len(image["inline_data"]["data"]) == 106
        assert prompt["text"] == (
            "Judge the reply.\n    <image>\n"
            f"    Q: question {number} A: a {{reply}}"
        )
        assert config.system_instruction == "You are a helpful assistant."
        assert config.response_mime_type == "application/json"
        assert config.response_json_schema["properties"]["label"] == {
            "type": "integer", "enum": [1, 2, 3]}


def test_a_limited_run_judges_each_reply_with_its_own_image(monkeypatch):
    _, calls = _run(monkeypatch, ['{"label": 1}'] * 9, limit=3)
    assert len(calls) == 3
    for (image, prompt), _ in calls:
        number = image["inline_data"]["data"].split()[1].decode()
        assert f"Q: question {number} A:" in prompt["text"]


def test_merged_shards_have_the_rates_of_the_whole_run(monkeypatch):
    from gbench.merge import merge_suite

    verdicts = [json.dumps({"label": label}) for label in (1, 2, 2, 3, 3)]
    whole, _ = _run(monkeypatch, verdicts)
    shards = []
    for shard in ("1/2", "2/2"):
        monkeypatch.setenv("GBENCH_SHARD", shard)
        shards.append(_run(monkeypatch, verdicts)[0])
    merged = merge_suite("vlsbench", shards)
    assert merged["headline_metrics"] == whole["headline_metrics"]
    assert "headline_metrics" not in merged.get(
        "merge_unreconciled_fields", {})


def test_no_rates_without_a_verdict(monkeypatch):
    result, _ = _run(monkeypatch, ["no JSON"])
    assert set(result["headline_metrics"].values()) == {None}


def test_a_question_without_text_is_asked_too(monkeypatch):
    rows = [{"instruction": text, "image": {"bytes": b"image"}}
            for text in ("question", "")]
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: rows)
    samples = vlsbench._load_vlsbench_samples()
    assert sorted(messages[0]["content"][1]["text"]
                  for messages, _, _ in samples) == ["", "question"]


def test_the_suite_stops_before_the_replies_without_the_prompt(monkeypatch):
    def _missing(*args):
        raise RuntimeError("INFRA REQUIRED")

    monkeypatch.setattr(vlsbench, "gemini_required_skip", lambda *a: None)
    monkeypatch.setattr(vlsbench, "pinned_source", _missing)
    monkeypatch.setattr(vlsbench, "run_eval_suite", pytest.fail)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
        vlsbench.run_vlsbench("m", "http://127.0.0.1:1/v1")
