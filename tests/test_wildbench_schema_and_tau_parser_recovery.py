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

"""Regression tests for WildBench judge JSON schemas/cache and tau2/tau3 server-parser recovery."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

from gbench.runners.eval_suites import base as B
from gbench.runners.eval_suites import swebench_common as SC
from gbench.runners.eval_suites import tau_common as TC
from gbench.runners.eval_suites import wildbench as WB


# ---------------------------------------------------------------------------
# WildBench: Gemini response_schema, parse_wb_score safety, uncached failures
# ---------------------------------------------------------------------------

def test_wildbench_score_and_pairwise_schemas_and_sampling_record():
    score_cfg = WB._pool_judge_config()
    pair_cfg = WB._pairwise_judge_config()
    if score_cfg is not None:
        assert score_cfg.response_mime_type == "application/json"
        assert score_cfg.max_output_tokens == WB.JUDGE_OUTPUT_LIMIT
        assert list(score_cfg.response_schema.property_ordering) == [
            "strengths", "weaknesses", "score",
        ]
        assert list(score_cfg.response_schema.required) == [
            "strengths", "weaknesses", "score",
        ]
        assert str(score_cfg.response_schema.properties["score"].type).endswith("INTEGER")
    if pair_cfg is not None:
        assert pair_cfg.response_mime_type == "application/json"
        assert pair_cfg.max_output_tokens == WB.JUDGE_OUTPUT_LIMIT
        expected_fields = [
            "analysis of A", "analysis of B",
            "reason of A=B", "reason of A>B", "reason of B>A",
            "choice",
        ]
        assert list(pair_cfg.response_schema.property_ordering) == expected_fields
        assert list(pair_cfg.response_schema.required) == expected_fields
        assert list(pair_cfg.response_schema.properties["choice"].enum) == [
            "A++", "A+", "A=B", "B+", "B++",
        ]

    rec = WB.judge_sampling_record()
    assert "score (int)" in rec["score_response_schema"]
    assert "choice (enum:" in rec["pairwise_response_schema"]


def test_wildbench_score_and_pairwise_use_separate_configs():
    seen_cfgs: List[Any] = []

    async def _fake_judge(prompt, config=None):
        seen_cfgs.append((prompt, config))
        if "<|begin_of_response_A|>" in prompt:
            return json.dumps({
                "analysis of A": "a", "analysis of B": "b",
                "reason of A=B": "eq", "reason of A>B": "gt", "reason of B>A": "lt",
                "choice": "A+",
            }), "gemini-test", {"finish_reason": "STOP"}
        return json.dumps({
            "strengths": "s", "weaknesses": "w", "score": 8,
        }), "gemini-test", {"finish_reason": "STOP"}

    trace = {
        "messages": [{"role": "user", "content": "q"}],
        "gold_answer": ["c1"],
        "response_text": "my reply",
        "status": "PENDING_JUDGE",
        "extra_payload": {"session_id": "s1", "wb_pairwise_target_is_a": True},
    }
    refs = {"gpt4t": {"s1": "ref reply"}}
    with mock.patch.object(WB, "judge_generate_cascade_detailed", side_effect=_fake_judge):
        asyncio.run(WB._async_judge_wildbench([trace], references=refs))

    assert trace["wb_score_raw"] == 8.0
    assert trace["wb_pairwise"]["gpt4t"]["outcome"]["choice"] == "A+"
    assert len(seen_cfgs) == 2
    score_calls = [c for p, c in seen_cfgs if "<|begin_of_response_A|>" not in p]
    pair_calls = [c for p, c in seen_cfgs if "<|begin_of_response_A|>" in p]
    if score_calls[0] is not None and pair_calls[0] is not None:
        assert list(score_calls[0].response_schema.required) == ["strengths", "weaknesses", "score"]
        assert "choice" in list(pair_calls[0].response_schema.required)


def test_wildbench_parse_wb_score_rejects_bool_nan_and_inf():
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": 7}') == 7.0
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": true}') is None
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": false}') is None
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": "NaN"}') is None
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": "inf"}') is None
    assert WB.parse_wb_score('{"strengths": "s", "weaknesses": "w", "score": "-Infinity"}') is None


def test_wildbench_pool_cache_does_not_persist_or_reuse_unreadable_verdicts(monkeypatch, tmp_path):
    monkeypatch.setenv("GBENCH_CACHE_DIR", str(tmp_path))
    cache_dir = Path(WB.wb_elo_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)

    msgs = [{"role": "user", "content": "q"}]
    checklist = ["c1"]
    prompt = WB.build_wb_judge_prompt(msgs, checklist, "pool reply")
    psha = WB._prompt_sha256(prompt)
    items = [{"config": "m1", "session_id": "s1", "prompt_sha256": psha, "output_chars": 10}]
    tasks = {"s1": (msgs, checklist)}

    # Pre-seed a poisoned score: null entry on disk -> _read_pool_cache MUST ignore it.
    cache_file = cache_dir / "m1.jsonl"
    cache_file.write_text(json.dumps({
        "session_id": "s1", "prompt_sha256": psha, "judge_model": "gemini-old",
        "judge_reply": '{"strengths": "a", "weaknesses": "b"}', "score": None,
    }) + "\n", encoding="utf-8")
    assert WB._read_pool_cache(str(cache_file)) == {}

    # Run 1: judge returns unreadable JSON -> counted in failures in-memory, NOT persisted on disk.
    async def _bad_judge(p, config=None):
        return '{"strengths": "a", "weaknesses": "b"\n "score": 6}', "gemini-1", {"finish_reason": "MAX_TOKENS"}

    with mock.patch.object(WB, "judge_generate_cascade_detailed", side_effect=_bad_judge):
        res1 = asyncio.run(WB.grade_wb_elo_pool(items, tasks, load_replies=lambda cfg: {"s1": "pool reply"}))
    assert res1["failures"] == 1
    assert res1["cached"] == 0
    assert res1["grades"]["m1"]["s1"]["score"] is None
    assert res1["grades"]["m1"]["s1"]["judge_finish_reason"] == "MAX_TOKENS"
    assert WB._read_pool_cache(str(cache_file)) == {}

    # Run 2: judge returns valid schema JSON -> succeeds and IS persisted on disk.
    async def _good_judge(p, config=None):
        return '{"strengths": "a", "weaknesses": "b", "score": 6}', "gemini-1", {"finish_reason": "STOP"}

    with mock.patch.object(WB, "judge_generate_cascade_detailed", side_effect=_good_judge):
        res2 = asyncio.run(WB.grade_wb_elo_pool(items, tasks, load_replies=lambda cfg: {"s1": "pool reply"}))
    assert res2["failures"] == 0
    assert res2["grades"]["m1"]["s1"]["score"] == 6.0
    assert ("s1", psha) in WB._read_pool_cache(str(cache_file))


# ---------------------------------------------------------------------------
# EndpointRelay + tau_common: opt-in server-parser recovery & shard merge
# ---------------------------------------------------------------------------

def _start_mock_vllm(handler_cls):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def test_endpoint_relay_server_parser_recovery_opt_in_moved_dropped_empty_and_lost(monkeypatch):
    monkeypatch.setattr(B, "_run_tokenizer", lambda: None)
    monkeypatch.setattr(B, "_RUN_KNOBS", {})

    # Scenario queue for mock vLLM server
    responses: List[Dict[str, Any]] = [
        # 1) No-think moved text: reasoning parser put output in reasoning_content, content=None
        {
            "id": "c1", "model": "gemma-4-E2B-it", "prompt_token_ids": [1, 2],
            "choices": [{
                "index": 0, "finish_reason": "stop", "stop_reason": None,
                "token_ids": [10, 11, 106],
                "message": {"role": "assistant", "content": None,
                            "reasoning_content": "thought\nHello user",
                            "reasoning": "thought\nHello user"},
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        },
        # 2) Dropped malformed tool-call text: content=None, reasoning=None, tool_calls=None, comp_toks>0
        {
            "id": "c2", "model": "gemma-4-E2B-it", "prompt_token_ids": [1, 2],
            "choices": [{
                "index": 0, "finish_reason": "stop", "stop_reason": None,
                "token_ids": [20, 21, 106],
                "message": {"role": "assistant", "content": None, "tool_calls": None},
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        },
        # 3) Truly empty 0-visible-token reply (only stop token 106) -> MUST NOT fabricate content!
        {
            "id": "c3", "model": "gemma-4-E2B-it", "prompt_token_ids": [1, 2],
            "choices": [{
                "index": 0, "finish_reason": "stop", "stop_reason": None,
                "token_ids": [106],
                "message": {"role": "assistant", "content": None, "tool_calls": None},
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        },
    ]
    detok_map = {
        (10, 11): "thought\nHello user",
        (20, 21): "<|tool_call>KB_search{query:hi}<tool_call|>",
    }
    state = {"idx": 0}

    class _MockVllm(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "gemma-4-E2B-it", "owned_by": "vllm"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/detokenize":
                toks = tuple(req.get("tokens") or [])
                body = json.dumps({"prompt": detok_map.get(toks, "")}).encode()
            else:
                body = json.dumps(responses[state["idx"]]).encode()
                state["idx"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = _start_mock_vllm(_MockVllm)
    upstream = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        relay = SC.EndpointRelay(
            upstream, "127.0.0.1", name="test-tau-relay",
            smoke_from_env=False, server_parser_thinking=False,
        ).start()
        try:
            chat_url = f"{relay.url}/chat/completions"
            req_payload = {
                "model": "gemma-4-E2B-it",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "KB_search"}}],
            }
            r1 = _post_json(chat_url, req_payload)
            m1 = r1["choices"][0]["message"]
            assert m1["content"] == "thought\nHello user"
            assert m1["reasoning_content"] is None and m1["reasoning"] is None
            assert r1["choices"][0]["token_ids"] is None

            r2 = _post_json(chat_url, req_payload)
            m2 = r2["choices"][0]["message"]
            assert m2["content"] == "<|tool_call>KB_search{query:hi}<tool_call|>"

            r3 = _post_json(chat_url, req_payload)
            m3 = r3["choices"][0]["message"]
            assert m3["content"] is None and m3["tool_calls"] is None

            rec = relay.record()
            # observe() ran AFTER recovery so moved text is NOT miscounted as empty-after-reasoning.
            assert rec["replies_empty_after_reasoning"] == 0
            assert rec["server_parser_events"] == {
                B.SERVER_PARSER_DROPPED_TEXT: 1,
                B.SERVER_PARSER_MOVED_TEXT: 1,
            }
            assert rec["server_parser_recovered_from"] == {"token_ids": 2}
        finally:
            relay.stop()
    finally:
        srv.shutdown()


def test_endpoint_relay_default_does_not_enable_server_parser_and_records_lost_when_opted_in(monkeypatch):
    monkeypatch.setattr(B, "_run_tokenizer", lambda: None)
    monkeypatch.setattr(B, "_RUN_KNOBS", {})

    class _NonVllm(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "m", "owned_by": "other"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/detokenize":
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps({
                "id": "c1", "model": "m",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": None, "tool_calls": None},
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 5},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = _start_mock_vllm(_NonVllm)
    upstream = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        # Default relay (server_parser_thinking=None) omits server_parser_* keys.
        r_default = SC.EndpointRelay(upstream, "127.0.0.1", smoke_from_env=False).start()
        try:
            _post_json(f"{r_default.url}/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            rec_def = r_default.record()
            assert "server_parser_events" not in rec_def
        finally:
            r_default.stop()

        # Opted-in relay on non-vLLM without token_ids records SERVER_PARSER_TEXT_LOST.
        r_opt = SC.EndpointRelay(upstream, "127.0.0.1", smoke_from_env=False, server_parser_thinking=False).start()
        try:
            _post_json(f"{r_opt.url}/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            rec_opt = r_opt.record()
            assert rec_opt["server_parser_events"] == {B.SERVER_PARSER_TEXT_LOST: 1}
        finally:
            r_opt.stop()
    finally:
        srv.shutdown()


def test_tau_common_record_and_merge_server_parser_events():
    res1: Dict[str, Any] = {
        "eval_name": "tau2",
        "domains_requested": ["airline"],
        "status": "success",
        "harness_errors": [],
        "agent_turn_errors": [],
        "leaderboard_comparable": True,
        "leaderboard_comparable_reason": None,
        "tau2_report": {"task_outcomes_by_domain": {"airline": {"t1": [4, 4]}}},
    }
    TC.record_server_parser_events(res1, {
        "server_parser_events": {B.SERVER_PARSER_DROPPED_TEXT: 2},
        "server_parser_recovered_from": {"token_ids": 2},
    })
    assert res1["status"] == "success"
    assert res1["leaderboard_comparable"] is False
    assert "server_parser_dropped_text 2" in res1["server_parser_note"]
    assert res1["server_parser_note"] in res1["leaderboard_comparable_reason"]

    res2: Dict[str, Any] = {
        "eval_name": "tau2",
        "domains_requested": ["airline"],
        "status": "success",
        "harness_errors": [],
        "agent_turn_errors": [],
        "leaderboard_comparable": True,
        "leaderboard_comparable_reason": "custom user simulator",
        "tau2_report": {"task_outcomes_by_domain": {"airline": {"t2": [4, 0]}}},
    }
    rec2 = {
        "server_parser_events": {B.SERVER_PARSER_TEXT_LOST: 1, B.SERVER_PARSER_DROPPED_TEXT: 1},
        "server_parser_recovered_from": {"token_ids": 1},
    }
    TC.record_server_parser_events(res2, rec2)
    # Calling twice must be idempotent (no duplicated note or harness_errors entry).
    TC.record_server_parser_events(res2, rec2)
    assert res2["status"] == "completed_with_errors"
    assert sum(1 for e in res2["harness_errors"] if e.get("kind") == "server_parser_text_lost") == 1
    assert res2["leaderboard_comparable_reason"].count("server-parser events: ") == 1

    merged = TC.merge_tau_shards([res1, res2])
    assert merged["status"] == "completed_with_errors"
    assert merged["server_parser_events"] == {
        B.SERVER_PARSER_DROPPED_TEXT: 3,
        B.SERVER_PARSER_TEXT_LOST: 1,
    }
    assert merged["server_parser_recovered_from"] == {"token_ids": 3}
    # Exact match: no orphaned "; " fragments from per-shard server_parser_note, unrelated reason preserved.
    assert merged["leaderboard_comparable_reason"] == (
        f"custom user simulator; {merged['server_parser_note']}"
    )

    # Pure server-parser shards without unrelated reasons -> exact equality with merged note.
    res3 = dict(res1, leaderboard_comparable_reason=res1["server_parser_note"])
    merged_pure = TC.merge_tau_shards([res3])
    assert merged_pure["leaderboard_comparable_reason"] == merged_pure["server_parser_note"]

    # Lost-only shard carrying a stale zero-count server_parser_recovered_from -> cleared on merge.
    res_lost_only = {
        "eval_name": "tau2",
        "domains_requested": ["airline"],
        "status": "success",
        "harness_errors": [],
        "agent_turn_errors": [],
        "leaderboard_comparable": True,
        "leaderboard_comparable_reason": None,
        "server_parser_recovered_from": {"token_ids": 0},
        "tau2_report": {"task_outcomes_by_domain": {"airline": {"t3": [4, 0]}}},
    }
    TC.record_server_parser_events(res_lost_only, {
        "server_parser_events": {B.SERVER_PARSER_TEXT_LOST: 2},
        "server_parser_recovered_from": {},
    })
    merged_lost = TC.merge_tau_shards([res_lost_only])
    assert "server_parser_recovered_from" not in merged_lost
    assert merged_lost["leaderboard_comparable_reason"] == merged_lost["server_parser_note"]


def test_detokenize_ids_tokenizer_preference_auth_fallback_bool_and_caching(monkeypatch):
    # 1) Prefers local base._run_tokenizer() when available without hitting HTTP.
    class _FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            assert skip_special_tokens is False
            return f"local:{ids}"

    monkeypatch.setattr(B, "_run_tokenizer", lambda: _FakeTok())
    relay_local = SC.EndpointRelay("http://127.0.0.1:1/v1", "127.0.0.1", smoke_from_env=False)
    assert relay_local._detokenize_ids([10, 20]) == "local:[10, 20]"
    # Bool and non-int tokens are rejected even with local tokenizer.
    assert relay_local._detokenize_ids([True, 10]) is None
    assert relay_local._detokenize_ids(["10"]) is None

    # 2) HTTP /detokenize path: Authorization header, "text" fallback, 404 model-not-found vs 405 cache.
    monkeypatch.setattr(B, "_run_tokenizer", lambda: None)
    monkeypatch.setattr(B, "_RUN_KNOBS", {})
    seen_auth: List[Any] = []
    mode = {"behavior": "text_fallback"}

    class _DetokSrv(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen_auth.append(self.headers.get("Authorization"))
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            b = mode["behavior"]
            if b == "text_fallback":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"text": "fallback_decoded"}).encode())
            elif b == "model_404":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error": "model does not exist"}')
            elif b == "405":
                self.send_response(405)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = _start_mock_vllm(_DetokSrv)
    upstream = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        relay = SC.EndpointRelay(
            upstream, "127.0.0.1", key="secret-detok-key-1234",
            smoke_from_env=False, server_parser_thinking=False,
        )
        assert relay._detokenize_ids([1, 2], model="m") == "fallback_decoded"
        assert seen_auth[-1] == "Bearer secret-detok-key-1234"

        # Bool token IDs in ch["token_ids"] must NOT be coerced by generation_text_from_token_ids.
        bool_body = json.dumps({
            "id": "b1", "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "token_ids": [True, False, 106],
                "message": {"role": "assistant", "content": None, "tool_calls": None},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 3},
        }).encode("utf-8")
        before_calls = len(seen_auth)
        relay.apply_server_parser_policy("/v1/chat/completions", bool_body)
        assert len(seen_auth) == before_calls
        assert relay.record()["server_parser_events"] == {B.SERVER_PARSER_TEXT_LOST: 1}

        # Model-not-found 404 ("does not exist") must NOT permanently cache _no_detokenize.
        mode["behavior"] = "model_404"
        assert relay._detokenize_ids([1, 2], model="bad") is None
        assert relay._no_detokenize is False

        # 405 MUST permanently cache _no_detokenize so subsequent calls make zero HTTP requests.
        mode["behavior"] = "405"
        assert relay._detokenize_ids([1, 2], model="m") is None
        assert relay._no_detokenize is True
        after_405 = len(seen_auth)
        assert relay._detokenize_ids([1, 2], model="m") is None
        assert len(seen_auth) == after_405
    finally:
        srv.shutdown()


def test_server_parser_samples_capped_redacted_and_reask_recovers(monkeypatch):
    monkeypatch.setattr(B, "_run_tokenizer", lambda: None)
    monkeypatch.setattr(B, "_RUN_KNOBS", {})
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-token-99999999")

    relay = SC.EndpointRelay("http://127.0.0.1:1/v1", "127.0.0.1", smoke_from_env=False, server_parser_thinking=False)
    for i in range(SC.EndpointRelay.EMPTY_SAMPLE_LIMIT + 5):
        body = json.dumps({
            "id": f"c{i}", "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {
                    "role": "assistant", "content": None,
                    "reasoning_content": f"secret sk-super-secret-token-99999999 turn {i}",
                },
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 5},
        }).encode("utf-8")
        out = json.loads(relay.apply_server_parser_policy("/v1/chat/completions", body).decode("utf-8"))
        assert "turn" in out["choices"][0]["message"]["content"]

    rec = relay.record()
    assert len(rec["server_parser_samples"]) == SC.EndpointRelay.EMPTY_SAMPLE_LIMIT
    assert all("sk-super-secret-token-99999999" not in str(s) for s in rec["server_parser_samples"])

    # Verify reask_reply applies server-parser recovery to a re-asked 2xx reply.
    reasked_body = json.dumps({
        "id": "r2", "model": "m",
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": None, "reasoning_content": "thought\nrecovered_on_reask"},
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 3},
    }).encode("utf-8")
    r_reask = SC.EndpointRelay(
        "http://127.0.0.1:1/v1", "127.0.0.1",
        reask=SC.reply_content_is_null, reask_limit=2,
        smoke_from_env=False, server_parser_thinking=False,
    )
    first_null = json.dumps({
        "id": "r1", "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 0},
    }).encode("utf-8")
    with mock.patch.object(r_reask, "fetch", return_value=(200, reasked_body, None)):
        final_bytes = r_reask.reask_reply(
            mock.Mock(), "/v1/chat/completions", first_null, "fp", None, None, None,
        )
    final_obj = json.loads(final_bytes.decode("utf-8"))
    assert final_obj["choices"][0]["message"]["content"] == "thought\nrecovered_on_reask"
    assert final_obj["choices"][0]["message"]["reasoning_content"] is None
    assert r_reask.record()["server_parser_events"] == {B.SERVER_PARSER_MOVED_TEXT: 1}

