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

"""Local HTTP stub tests for pretraining completion log-likelihood suites."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

from gbench.runners import evals as E
from gbench.runners.eval_suites import (
    arc_challenge,
    arc_easy,
    boolq,
    hellaswag,
    piqa,
    winogrande,
)


class _StubTokenizer:
    bos_token_id = None
    eos_token_id = 2

    def encode(self, text: str):
        return [ord(c) + 10 for c in text]


def _start_choice_server(preferred_substring: str):
    """Return higher log-prob (-0.1/tok) when decoded prompt contains preferred_substring."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt_ids = body["prompt"][0]
            decoded = "".join(chr(max(32, i - 10)) for i in prompt_ids)
            lp = -0.1 if preferred_substring in decoded else -2.0
            lps = [None] + [lp] * (len(prompt_ids) - 1)
            raw = json.dumps({"choices": [{"logprobs": {"token_logprobs": lps}}]}).encode("utf-8")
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


def test_hellaswag_runner(monkeypatch):
    assert hellaswag.preprocess_hellaswag("A [title]B [step] C") == "A. B C"
    monkeypatch.setattr(hellaswag, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        hellaswag, "_load_hellaswag_samples",
        lambda limit=None, n_shot=0: [{
            "row_idx": 0, "activity_label": "Cooking", "context": "Cooking: She pours",
            "choices": ["wrong ending", "right ending", "bad ending", "nope ending"], "gold": 1,
        }],
    )
    server, url = _start_choice_server("right ending")
    try:
        res = hellaswag.run_hellaswag("m", url, eval_n_shot=0)
        assert res["status"] == "success"
        assert res["accuracy"] == 100.0
    finally:
        server.shutdown()


def test_arc_challenge_and_easy_runners(monkeypatch):
    monkeypatch.setattr(arc_challenge, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(arc_easy, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    sample = [{
        "row_idx": 0, "id": "q1", "context": "Question: Water boils at?\nAnswer:",
        "choices": ["10C", "100C", "0C", "50C"], "gold": 1,
    }]
    monkeypatch.setattr(arc_challenge, "_load_arc_samples", lambda *a, **kw: sample)
    monkeypatch.setattr(arc_easy, "_load_arc_samples", lambda *a, **kw: sample)
    server, url = _start_choice_server("100C")
    try:
        r_c = arc_challenge.run_arc_challenge("m", url)
        r_e = arc_easy.run_arc_easy("m", url)
        assert r_c["status"] == "success" and r_c["accuracy"] == 100.0
        assert r_e["status"] == "success" and r_e["accuracy"] == 100.0
    finally:
        server.shutdown()


def test_winogrande_piqa_boolq_runners(monkeypatch):
    monkeypatch.setattr(winogrande, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        winogrande, "_load_winogrande_samples",
        lambda limit=None, n_shot=0: [{
            "row_idx": 0, "context_1": "The trophy", "context_2": "The suitcase",
            "continuation": " was too big.", "gold": 0,
        }],
    )
    server_wg, url_wg = _start_choice_server("trophy")
    try:
        r_wg = winogrande.run_winogrande("m", url_wg)
        assert r_wg["status"] == "success" and r_wg["accuracy"] == 100.0
    finally:
        server_wg.shutdown()

    monkeypatch.setattr(piqa, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        piqa, "_load_piqa_samples",
        lambda limit=None, n_shot=0: [{
            "row_idx": 0, "context": "Question: Boil water\nAnswer:",
            "choices": ["use stove", "use fridge"], "gold": 0,
        }],
    )
    server_piqa, url_piqa = _start_choice_server("stove")
    try:
        r_piqa = piqa.run_piqa("m", url_piqa)
        assert r_piqa["status"] == "success" and r_piqa["accuracy"] == 100.0
    finally:
        server_piqa.shutdown()

    monkeypatch.setattr(boolq, "load_tokenizer", lambda *a, **kw: _StubTokenizer())
    monkeypatch.setattr(
        boolq, "_load_boolq_samples",
        lambda limit=None, n_shot=0: [{
            "row_idx": 0, "context": "Sky is blue.\nQuestion: Is sky blue?\nAnswer:",
            "choices": ["no", "yes"], "gold": 1,
        }],
    )
    server_bq, url_bq = _start_choice_server(" yes")
    try:
        r_bq = boolq.run_boolq("m", url_bq)
        assert r_bq["status"] == "success" and r_bq["accuracy"] == 100.0
    finally:
        server_bq.shutdown()


def _serve_rows(monkeypatch, path, config, rows):
    """Serve rows[split] for one Hub dataset and no other."""
    import datasets

    def load_dataset(*name, split, revision):
        assert name == (path, config)
        return rows[split]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)


def test_boolq_passages_start_with_their_title(monkeypatch):
    _serve_rows(monkeypatch, "aps/super_glue", "boolq", {
        "train": [
            {"passage": "Iron -- Iron is a metal.", "question": "is iron a metal", "label": 1},
            {"passage": "Sun -- The Sun is hot.", "question": "is the sun cold", "label": 0},
        ],
        "validation": [
            {"passage": "Sky -- The sky is blue.", "question": "is the sky red", "label": 0},
            {"passage": "Salt -- Salt dissolves.", "question": "does it dissolve", "label": 1},
        ],
    })
    asked = [
        ("Sky -- The sky is blue.\nQuestion: is the sky red?\nAnswer:", 0),
        ("Salt -- Salt dissolves.\nQuestion: does it dissolve?\nAnswer:", 1),
    ]
    assert [(r["context"], r["gold"]) for r in boolq._load_boolq_samples()] == asked
    shots = (
        "Iron -- Iron is a metal.\nQuestion: is iron a metal?\nAnswer: yes\n\n"
        "Sun -- The Sun is hot.\nQuestion: is the sun cold?\nAnswer: no\n\n"
    )
    rows = boolq._load_boolq_samples(n_shot=2)
    assert [(r["context"], r["gold"]) for r in rows] == [(shots + c, g) for c, g in asked]


def test_winogrande_puts_one_space_between_option_and_suffix(monkeypatch):
    row = {"sentence": "Ann thanked Bo because _  had helped. ",
           "option1": "Ann", "option2": "Bo", "answer": "2"}
    _serve_rows(monkeypatch, "allenai/winogrande", "winogrande_xl",
                {"train": [row], "validation": [row]})
    asked = winogrande._load_winogrande_samples(n_shot=1)[0]
    shot = "Ann thanked Bo because Bo had helped.\n\n"
    assert asked["context_1"] == shot + "Ann thanked Bo because Ann"
    assert asked["context_2"] == shot + "Ann thanked Bo because Bo"
    assert (asked["continuation"], asked["gold"]) == (" had helped.", 1)


def test_completion_suites_in_pillar_8_and_pt_meta():
    pt = E.builtin_pt_suites()
    for name in ("hellaswag", "arc_challenge", "arc_easy", "winogrande", "piqa", "boolq"):
        assert name in pt
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()
