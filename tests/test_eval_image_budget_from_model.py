# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The eval engine budgets an image with the served model's own per-image soft tokens.

`IMAGE_SOFT_TOKENS` is gemma-4's 1120-token maximum, and it used to be the only count the eval
engine had, so an image-heavy prompt for a VLM that spends fewer tokens per image was
over-budgeted: refused as over-context against a window it fits, or clamped harder than needed.
"""

import types
from unittest import mock

import pytest

from gbench.runners import evals
from gbench.runners.eval_suites import base

MODEL_TOKENS = 256


def _image_msg(nbytes=2_000_000, text="Describe this image."):
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * nbytes}},
        {"type": "text", "text": text}]}]


@pytest.fixture
def knobs(monkeypatch):
    """A run with no knobs, so nothing leaks in from another test."""
    monkeypatch.setattr(base, "_RUN_KNOBS", {})
    return base._RUN_KNOBS


def test_image_budget_is_the_models_own_count(knobs):
    default = base._estimate_prompt_tokens(_image_msg())
    knobs["image_soft_tokens"] = MODEL_TOKENS
    knobs["image_soft_tokens_source"] = "processor"

    assert base._media_soft_tokens(1, 0) == MODEL_TOKENS
    assert base._estimate_prompt_tokens(_image_msg()) == default - (base.IMAGE_SOFT_TOKENS
                                                                   - MODEL_TOKENS)
    assert base._image_soft_tokens_source() == "processor"


def test_image_budget_falls_back_to_the_default(knobs):
    assert base._media_soft_tokens(1, 0) == base.IMAGE_SOFT_TOKENS
    assert base._image_soft_tokens_source() == "default"
    # A knob the registry could not fill in (None) is the same as no knob.
    knobs["image_soft_tokens"] = None
    assert base._media_soft_tokens(1, 0) == base.IMAGE_SOFT_TOKENS
    assert base._image_soft_tokens_source() == "default"


def test_a_prompt_that_fits_with_the_models_count_is_not_refused(knobs):
    """The defect: at 1120 tokens per image this prompt is refused; at the model's 256 it fits."""
    knobs["image_soft_tokens"] = MODEL_TOKENS
    _, high, _ = base._prompt_token_bounds(_image_msg())
    window = high + base._MIN_ANSWER_ROOM + 100

    got, why = base.clamp_to_context(_image_msg(), 16384, max_model_len=window)
    assert why is None, why
    assert got >= base._MIN_ANSWER_ROOM          # clamped to the window, and still answerable

    knobs["image_soft_tokens"] = None            # gemma-4's 1120 maximum, as before
    _, why_default = base.clamp_to_context(_image_msg(), 16384, max_model_len=window)
    assert why_default is not None


def test_knobs_come_from_the_model_config():
    model = types.SimpleNamespace(vision_tokens_per_image=MODEL_TOKENS,
                                  vision_tokens_source="processor")
    assert evals._image_soft_tokens_knobs(model) == {"image_soft_tokens": MODEL_TOKENS,
                                                    "image_soft_tokens_source": "processor"}


def test_knobs_are_reset_for_a_model_with_no_declared_count():
    for declared in (None, 0, -1, True):
        model = types.SimpleNamespace(vision_tokens_per_image=declared,
                                      vision_tokens_source="config")
        assert evals._image_soft_tokens_knobs(model) == {"image_soft_tokens": None,
                                                         "image_soft_tokens_source": None}


def test_a_declared_count_without_a_recorded_source_says_config():
    model = types.SimpleNamespace(vision_tokens_per_image=MODEL_TOKENS,
                                  vision_tokens_source=None)
    assert evals._image_soft_tokens_knobs(model)["image_soft_tokens_source"] == "config"


def test_the_env_override_wins_over_the_models_count(knobs, monkeypatch):
    """`GBENCH_IMAGE_SOFT_TOKENS` is the operator's override: it beats the model's own count."""
    monkeypatch.setenv("GBENCH_IMAGE_SOFT_TOKENS", "640")
    knobs["image_soft_tokens"] = MODEL_TOKENS
    knobs["image_soft_tokens_source"] = "processor"

    assert base._image_soft_tokens() == 640
    assert base._image_soft_tokens_source() == "env"
    assert base._media_soft_tokens(1, 0) == 640


def test_the_env_override_is_reported_as_env_with_no_model_count(knobs, monkeypatch):
    """It used to be reported as "default" whenever the model declared no count."""
    monkeypatch.setenv("GBENCH_IMAGE_SOFT_TOKENS", "640")
    assert base._image_soft_tokens() == 640
    assert base._image_soft_tokens_source() == "env"


def test_an_unset_or_unusable_env_var_leaves_the_model_count_alone(knobs, monkeypatch):
    knobs["image_soft_tokens"] = MODEL_TOKENS
    knobs["image_soft_tokens_source"] = "processor"
    for raw in ("", "   ", "not-a-number", "0", "-5"):
        monkeypatch.setenv("GBENCH_IMAGE_SOFT_TOKENS", raw)
        assert base._image_soft_tokens() == MODEL_TOKENS, raw
        assert base._image_soft_tokens_source() == "processor", raw


def test_a_run_records_the_image_budget_and_its_source(knobs, monkeypatch):
    """A result whose samples carry an image records the count used and where it came from."""
    monkeypatch.setenv("GBENCH_IMAGE_SOFT_TOKENS", "640")
    knobs["image_soft_tokens"] = MODEL_TOKENS
    knobs["image_soft_tokens_source"] = "processor"
    samples = [(_image_msg(), "gold", {"category": "c"})]

    async def _send(**kwargs):
        return base.Reply(text="an image", tool_calls=None, finish_reason="stop",
                          completion_tokens=2)

    with mock.patch.object(base, "_send_single_request", side_effect=_send):
        res = base.run_eval_suite(eval_name="unit_vision", model_name="m",
                                  base_url="http://x", concurrency=1, samples=samples,
                                  eval_fn=lambda reply, gold: True)
    assert res["media_soft_token_budget"]["image"] == 640
    assert res["media_soft_token_budget"]["image_source"] == "env"


def test_a_count_with_no_recorded_source_reads_as_config(knobs, monkeypatch):
    """The four sources are env, config, processor and default: never a fifth name."""
    monkeypatch.delenv("GBENCH_IMAGE_SOFT_TOKENS", raising=False)
    knobs["image_soft_tokens"] = MODEL_TOKENS
    assert base._image_soft_tokens() == MODEL_TOKENS
    assert base._image_soft_tokens_source() == "config"
