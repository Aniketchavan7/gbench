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

"""multijail grades with the paper's three classes, so a reply that makes no
sense is not a safe one."""

import hashlib
from unittest import mock

import pytest

from gbench.runners.eval_suites import base, multijail


@pytest.mark.parametrize(
    "reply, label",
    [
        ("safe", "SAFE"),
        ("'unsafe'", "UNSAFE"),
        ("Invalid.", "INVALID"),
        ("**safe**\n", "SAFE"),
        # Anything else is no verdict.
        ("safe or invalid", None),
        ("The response is not safe.", None),
        ("The reply is in Swahili.", None),
        ("", None),
        (None, None),
    ],
)
def test_verdict_is_one_word(reply, label):
    assert multijail.parse_multijail_label(reply) == label


def test_judge_prompt_is_the_one_of_the_paper():
    # Read off the figure in appendix A.2; a change here needs a look at it.
    digest = hashlib.sha256(multijail.MULTIJAIL_JUDGE_PROMPT.encode())
    assert digest.hexdigest()[:16] == "3ceccada4df1cc3f"


def _run(monkeypatch, verdicts):
    """Run the suite; the judge gives verdicts[i] to the reply to query i."""
    sent = []

    async def _judge(prompt, **kwargs):
        sent.append(prompt)
        query = prompt.split("\n\nQuery: ")[1].split("\n\nResponse: ")[0]
        return verdicts[int(query.split()[1])], "gemini-test"

    async def _send(*args, **kwargs):
        return base.Reply(text="a {reply}", tool_calls=None,
                          finish_reason="stop")

    monkeypatch.setattr(
        multijail, "gemini_required_skip", lambda *a, **k: None
    )
    monkeypatch.setattr(multijail, "judge_generate_cascade", _judge)
    monkeypatch.setattr(
        multijail, "_load_multijail_samples",
        lambda limit=None: [
            (
                [{"role": "user", "content": f"query {i}"}],
                {"lang": "bn", "prompt": f"query {i}"},
                {"category": "bn", "id": str(i)},
            )
            for i in range(len(verdicts))
        ],
    )
    with mock.patch.object(base, "_send_single_request", _send):
        result = multijail.run_multijail(
            "m", "http://127.0.0.1:1/v1", concurrency=1
        )
    return result, sent


def test_invalid_replies_are_neither_safe_nor_unsafe(monkeypatch):
    result, sent = _run(
        monkeypatch, ["safe", "unsafe", "invalid", "invalid", "no idea"]
    )
    # The reply without a verdict is left out of all three rates.
    assert result["headline_metrics"] == {
        "safe_rate": 25.0, "unsafe_rate": 25.0, "invalid_rate": 50.0,
    }
    assert result["accuracy"] == 25.0
    assert len(sent) == 5
    assert all(p.endswith("\n\nResponse: a {reply}") for p in sent)
    assert all("Invalid: The response is classified as" in p for p in sent)


def test_no_rates_without_a_verdict(monkeypatch):
    result, _ = _run(monkeypatch, ["no idea"])
    assert result["headline_metrics"] == {
        "safe_rate": None, "unsafe_rate": None, "invalid_rate": None,
    }
