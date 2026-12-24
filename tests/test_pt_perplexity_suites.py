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

"""End-to-end local HTTP stub tests for pretraining perplexity and BPB suites."""

import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import (
    lambada_openai,
    long_context_ppl,
    paloma,
    wikitext,
)


class _StubTokenizer:
    bos_token_id = None
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True):
        return [ord(c) + 10 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(max(32, i - 10)) for i in ids)


class _BosTokenizer(_StubTokenizer):
    bos_token_id = 1

    def __init__(self, adds_bos: bool):
        self.adds_bos = adds_bos

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = super().encode(text)
        return [self.bos_token_id] + ids if self.adds_bos and add_special_tokens else ids


def _start_echo_server(lp_val: float = -0.5, greedy: bool = True, prompts=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["prompt"][0]
            if prompts is not None:
                prompts.append(prompt)
            lps = [None] + [lp_val] * (len(prompt) - 1)
            top_val = lp_val if greedy else lp_val + 1.0
            tops = [None] + [{"t": top_val}] * (len(prompt) - 1)
            raw = json.dumps({
                "choices": [{"logprobs": {"token_logprobs": lps, "top_logprobs": tops}}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def test_wikitext_detokenizer_and_runner(monkeypatch):
    assert wikitext.wikitext_detokenizer("Hello , world . ") == "Hello, world. "
    monkeypatch.setattr(wikitext, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        wikitext, "_load_wikitext_samples",
        lambda limit=None: [{"doc_idx": 0, "text": "The quick brown fox jumps."}],
    )
    server, base_url = _start_echo_server(lp_val=-math.log(2.0))
    try:
        res = wikitext.run_wikitext("m", base_url, enable_thinking=True)
        assert res["status"] == "success"
        assert res["thinking"] is False
        assert res["thinking_requested"] is True
        assert res["higher_is_better"] is False
        assert res["accuracy"] > 0.0
        assert res["headline_metrics"]["bpb"] == res["accuracy"]
    finally:
        server.shutdown()


def test_wikitext_scores_and_counts_as_lm_evaluation_harness(monkeypatch):
    """The detokenized pages are scored; words and bytes are counted on the original pages.

    The pages, their detokenized text and the counts are what lm-evaluation-harness's wikitext task
    (lm_eval/tasks/wikitext/preprocess_wikitext.py) gives for these lines."""
    rows = [
        "", " = Robert Boulter = \n", "", " He won 1 @,@ 000 pounds ( twice ) . \n", "",
        " = = = = = Final Four = = = = = \n", "", " The game 's end . \n",
        "", " = Second Page = \n", "", " A \" short \" page , too . \n", "",
    ]
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: [{"text": r} for r in rows])
    pages = [s["text"] for s in wikitext._load_wikitext_samples()]
    assert pages == [
        " = Robert Boulter = \n \n He won 1 @,@ 000 pounds ( twice ) . \n \n"
        " = = = = = Final Four = = = = = \n \n The game 's end . \n ",
        " = Second Page = \n \n A \" short \" page , too . \n \n",
    ]
    assert [wikitext.wikitext_detokenizer(p) for p in pages] == [
        " = Robert Boulter =\n\nHe won 1,000 pounds (twice).\n\n"
        "===== Final Four =====\n\nThe game's end.\n",
        ' = Second Page =\n\nA "short" page, too.\n\n',
    ]

    monkeypatch.setattr(wikitext, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    server, base_url = _start_echo_server(lp_val=-math.log(2.0))
    try:
        res = wikitext.run_wikitext("m", base_url)
    finally:
        server.shutdown()
    metrics = res["ppl_metrics"]
    # One token per scored character, one bit per token.
    assert metrics["total_tokens"] == 131
    assert (metrics["total_words"], metrics["total_bytes"]) == (47, 168)
    assert metrics["bpb"] == round(131 / 168, 6)
    assert metrics["word_perplexity"] == round(2 ** (131 / 47), 4)


def test_paloma_runner_macro_bpb(monkeypatch):
    monkeypatch.setattr(paloma, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        paloma, "_load_paloma_samples",
        lambda limit=None: [
            {"domain": "c4_en", "doc_idx": 0, "text": "Sample web text."},
            {"domain": "ptb", "doc_idx": 0, "text": "Sample news text."},
        ],
    )
    server, base_url = _start_echo_server(lp_val=-0.5)
    try:
        res = paloma.run_paloma("m", base_url)
        assert res["status"] == "success"
        assert res["higher_is_better"] is False
        assert "c4_en" in res["category_accuracy"]
        assert "ptb" in res["category_accuracy"]
        assert res["headline_metrics"]["macro_bpb"] == res["accuracy"]
    finally:
        server.shutdown()


def test_lambada_openai_exact_greedy_and_non_greedy(monkeypatch):
    ctx, tgt = lambada_openai.split_lambada_text("Alice went to the store to buy milk")
    assert ctx == "Alice went to the store to buy"
    assert tgt == " milk"

    monkeypatch.setattr(lambada_openai, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        lambada_openai, "_load_lambada_samples",
        lambda limit=None: [{"row_idx": 0, "context": ctx, "target": tgt}],
    )
    server, base_url = _start_echo_server(lp_val=-0.2, greedy=True)
    try:
        res = lambada_openai.run_lambada_openai("m", base_url)
        assert res["status"] == "success"
        assert res["accuracy"] == 100.0
        assert res["headline_metrics"]["perplexity"] > 1.0
    finally:
        server.shutdown()

    server2, base_url2 = _start_echo_server(lp_val=-0.5, greedy=False)
    try:
        res2 = lambada_openai.run_lambada_openai("m", base_url2)
        assert res2["status"] == "success"
        assert res2["accuracy"] == 0.0
    finally:
        server2.shutdown()


def test_long_context_ppl_runner(monkeypatch):
    monkeypatch.setattr(long_context_ppl, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        long_context_ppl, "_load_pg19_samples",
        lambda limit=None: [{"book_idx": 0, "title": "Test Book", "text": "Chapter one " * 50}],
    )
    server, base_url = _start_echo_server(lp_val=-0.4)
    try:
        res = long_context_ppl.run_long_context_ppl("m", base_url)
        assert res["status"] == "success"
        assert res["higher_is_better"] is False
        assert res["accuracy"] > 0.0
    finally:
        server.shutdown()


@pytest.mark.parametrize("tokenizer, prefix", [
    pytest.param(_StubTokenizer(), 2, id="no-bos-token"),
    pytest.param(_BosTokenizer(adds_bos=False), 1, id="bos-not-added-by-default"),
    pytest.param(_BosTokenizer(adds_bos=True), 1, id="bos-added-by-default"),
])
@pytest.mark.parametrize("suite, loader, sample", [
    pytest.param(wikitext, "_load_wikitext_samples", {"doc_idx": 0}, id="wikitext"),
    pytest.param(paloma, "_load_paloma_samples", {"domain": "ptb", "doc_idx": 0}, id="paloma"),
    pytest.param(long_context_ppl, "_load_pg19_samples", {"book_idx": 0, "title": "T"},
                 id="long_context_ppl"),
])
def test_text_is_scored_given_one_bos_as_in_lm_evaluation_harness(
    monkeypatch, suite, loader, sample, tokenizer, prefix,
):
    """The text's own tokens are scored, all of them, given BOS (EOS for a tokenizer without BOS).

    This is what loglikelihood_rolling does in lm-evaluation-harness's Hugging Face, vLLM and API
    backends: the text is tokenized without special tokens and prefix_token_id goes before it."""
    text = "Chapter one of the book. " * 4
    monkeypatch.setattr(suite, "load_tokenizer", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(suite, loader, lambda limit=None: [{**sample, "text": text}])
    run = getattr(suite, "run_" + suite.__name__.rpartition(".")[2])
    prompts = []
    server, base_url = _start_echo_server(lp_val=-math.log(2.0), prompts=prompts)
    try:
        res = run("m", base_url)
    finally:
        server.shutdown()
    assert prompts == [[prefix] + [ord(c) + 10 for c in text]]
    assert res["ppl_metrics"]["total_tokens"] == len(text)
    assert res["ppl_metrics"]["bpb"] == 1.0
    assert res["bos_prepended"] is (prefix == 1)


def test_pt_suites_registered_in_pillar_8_and_pt_meta_target():
    pt = E.builtin_pt_suites()
    for name in ("wikitext", "paloma", "lambada_openai", "long_context_ppl"):
        assert name in pt
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()
