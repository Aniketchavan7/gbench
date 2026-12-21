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

"""Local HTTP stub tests for base generative few-shot completion suites."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

from gbench.runners import evals as E
from gbench.runners.eval_suites import (
    bbh,
    gsm8k_base,
    humaneval_base,
    mbpp_base,
    nq_open,
    triviaqa,
)


def _start_gen_server(reply_text: str):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(length).decode("utf-8"))
            raw = json.dumps({
                "choices": [{"text": reply_text, "finish_reason": "stop"}]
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


def test_triviaqa_and_nq_open_runners(monkeypatch):
    assert triviaqa.is_triviaqa_match("The Paris!", ["paris"])
    monkeypatch.setattr(
        triviaqa, "_load_triviaqa_samples",
        lambda limit=None, n_shot=5: [{
            "row_idx": 0, "question_id": "t1", "prompt": "Question: Capital of France?\nAnswer:",
            "aliases": ["Paris"],
        }],
    )
    monkeypatch.setattr(
        nq_open, "_load_nq_samples",
        lambda limit=None, n_shot=5: [{
            "row_idx": 0, "prompt": "Q: Capital of France?\nA:", "answers": ["Paris"],
        }],
    )
    server, url = _start_gen_server(" Paris")
    try:
        r_t = triviaqa.run_triviaqa("m", url)
        r_n = nq_open.run_nq_open("m", url)
        assert r_t["status"] == "success" and r_t["accuracy"] == 100.0
        assert r_n["status"] == "success" and r_n["accuracy"] == 100.0
    finally:
        server.shutdown()


def test_bbh_and_gsm8k_base_runners(monkeypatch):
    assert bbh.extract_bbh_answer("Therefore, the answer is True.") == "True"
    assert gsm8k_base.extract_gsm8k_number("2 + 2 = 4\n#### 4") == "4"

    monkeypatch.setattr(
        bbh, "_load_bbh_samples",
        lambda limit=None, n_shot=3: [{
            "subtask": "boolean_expressions", "row_idx": 0,
            "prompt": "Q: not False\nA:", "gold": "True",
        }],
    )
    server_b, url_b = _start_gen_server(" True")
    try:
        r_b = bbh.run_bbh("m", url_b)
        assert r_b["status"] == "success" and r_b["accuracy"] == 100.0
    finally:
        server_b.shutdown()

    monkeypatch.setattr(
        gsm8k_base, "_load_gsm8k_base_samples",
        lambda limit=None, n_shot=8: [{
            "row_idx": 0, "prompt": "Question: 2+2?\nAnswer:", "gold": "4",
        }],
    )
    server_g, url_g = _start_gen_server(" 2 + 2 is 4.\n#### 4")
    try:
        r_g = gsm8k_base.run_gsm8k_base("m", url_g)
        assert r_g["status"] == "success" and r_g["accuracy"] == 100.0
    finally:
        server_g.shutdown()


def test_humaneval_base_and_mbpp_base_runners(monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "none")
    monkeypatch.setattr(
        humaneval_base, "_load_humaneval_samples",
        lambda limit=None: [{
            "row_idx": 0, "task_id": "HumanEval/0",
            "prompt": "def add(a, b):\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
            "entry_point": "add",
        }],
    )
    server_he, url_he = _start_gen_server("    return a + b\n")
    try:
        r_he = humaneval_base.run_humaneval_base("m", url_he)
        assert r_he["status"] == "success" and r_he["accuracy"] == 100.0
    finally:
        server_he.shutdown()

    monkeypatch.setattr(
        mbpp_base, "_load_mbpp_samples",
        lambda limit=None: [{
            "row_idx": 0, "task_id": "1",
            "prompt": '"""Return double of x."""\n',
            "test_imports": [],
            "test_list": ["assert dbl(4) == 8"],
        }],
    )
    server_mb, url_mb = _start_gen_server("def dbl(x):\n    return x * 2\n")
    try:
        r_mb = mbpp_base.run_mbpp_base("m", url_mb)
        assert r_mb["status"] == "success" and r_mb["accuracy"] == 100.0
    finally:
        server_mb.shutdown()


def test_pt_generative_suites_in_pillar_8():
    pt = E.builtin_pt_suites()
    for name in ("triviaqa", "nq_open", "bbh", "gsm8k_base", "humaneval_base", "mbpp_base"):
        assert name in pt
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()


def test_completion_timeout_scales_with_max_tokens():
    from gbench.runners.eval_suites.loglikelihood_common import (
        DEFAULT_REQUEST_TIMEOUT_S,
        completion_timeout_s,
    )

    assert completion_timeout_s(None) >= DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(64) >= DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(16384) > DEFAULT_REQUEST_TIMEOUT_S
    assert completion_timeout_s(32768) > completion_timeout_s(16384)
