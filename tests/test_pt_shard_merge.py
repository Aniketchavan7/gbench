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

"""wikitext, paloma, long_context_ppl and bbh: a sharded run merges to the unsharded run.

The real run_* functions run against a local /v1/completions stub; only the datasets module and
the tokenizer are replaced, so the loaders, the shard selection and the scoring are the suites'
own."""

import copy
import importlib
import json
import sys
import threading
import types
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gbench.merge import MergeError, merge_runs, merge_suite
from gbench.runners.eval_suites.bbh import BBH_SUBTASKS
from gbench.runners.eval_suites.paloma import PALOMA_DOMAINS

PPL_SUITES = ("wikitext", "paloma", "long_context_ppl")
SUITES = (*PPL_SUITES, "bbh")
#: A document or question holding this character gets no usable reply from the stub.
FAIL = "~"


class _Tokenizer:
    bos_token_id = None
    eos_token_id = 2

    def encode(self, text, add_special_tokens=True):
        return [ord(c) + 10 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 10) for i in ids)


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        if body.get("echo"):
            ids = prompt[0]
            failed = ord(FAIL) + 10 in ids
            # content-dependent, so an average of the shards' scores is not the union's score
            lps = [None] + [-0.1 - (t * 31 + i) % 97 / 40 for i, t in enumerate(ids[1:])]
            choice = {"logprobs": {"token_logprobs": lps,
                                   "top_logprobs": [None] + [{"t": lp} for lp in lps[1:]]}}
        else:
            failed = FAIL in prompt
            choice = {"text": " no" if zlib.crc32(prompt.encode()) % 3 == 0 else " yes",
                      "finish_reason": "stop"}
        raw = json.dumps({"choices": [] if failed else [choice]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        return


def _text(i, fail):
    return f"text {i} " + "word and more " * (3 + 5 * i) + (FAIL if fail else "")


def _rows(name, config, split, fail):
    """Uneven sizes; with `fail`, one item that is never the first of a 2- or 3-way shard."""
    if "wikitext" in name:
        return [{"text": t} for i in range(8)
                for t in (f" = Title {i} = \n", _text(i, fail and i == 5))]
    if "pg19" in name:
        return [{"text": _text(i, fail and i == 5), "short_book_title": f"b{i}"}
                for i in range(8)]
    if "paloma" in name:
        d = PALOMA_DOMAINS.index(config)          # 1, 2 or 3 documents: some in one shard only
        return [{"text": f"{config} " + _text(d + i, fail and (d, i) == (2, 2))}
                for i in range(1 + d % 3)]
    if "bbh" in name:
        t = BBH_SUBTASKS.index(config)            # the first 3 rows are the exemplars
        return [{"input": f"{config} {i}" + (FAIL if fail and (t, i) == (2, 5) else ""),
                 "target": "yes"} for i in range(4 + t % 3)]
    if "trivia" in name:
        return [{"question": f"{split} {i}", "question_id": f"q{i}",
                 "answer": {"value": "yes", "aliases": ["yes"]}} for i in range(9)]
    raise KeyError(name)


@pytest.fixture
def run(monkeypatch):
    """run(suite, shard=None, limit=None, fail=False) -> the suite's result."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"

    def _run(suite, shard=None, limit=None, fail=False):
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda name, config=None, split=None, revision=None: _rows(
            name, config, split, fail)
        monkeypatch.setitem(sys.modules, "datasets", fake)
        module = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
        if hasattr(module, "load_tokenizer"):
            monkeypatch.setattr(module, "load_tokenizer", lambda *a, **k: _Tokenizer())
        if shard:
            monkeypatch.setenv("GBENCH_SHARD", shard)
        else:
            monkeypatch.delenv("GBENCH_SHARD", raising=False)
        res = getattr(module, f"run_{suite}")("m", url, limit=limit)
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
        res.update(eval_limit=limit, model_short="m", format="hf")   # stamped by the eval runner
        return json.loads(json.dumps(res))

    yield _run
    server.shutdown()
    server.server_close()


def _shards(run, suite, n, **kw):
    return [run(suite, f"{i}/{n}", **kw) for i in range(1, n + 1)]


def _comparable(res):
    """The fields a merge must reproduce; the merged traces are in shard order."""
    skip = {"duration_s", "duration_s_by_shard", "shard", "shard_index", "shard_count",
            "shard_applied"}
    out = {k: v for k, v in res.items() if k not in skip and v is not None}
    out["sample_traces"] = sorted(
        ({k: v for k, v in t.items() if k != "sample_idx"} for t in res["sample_traces"]),
        key=lambda t: t["sample_key"])
    return out


def _assert_same(a, b, where=""):
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), where
        for k in a:
            _assert_same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-6), where
    else:
        assert a == b, where


@pytest.mark.parametrize("fail", [False, True], ids=["all_scored", "one_failed"])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("suite", SUITES)
def test_shards_merge_to_the_unsharded_run(run, suite, n, fail):
    full = run(suite, fail=fail)
    shards = _shards(run, suite, n, fail=fail)
    merged = merge_suite(suite, shards)
    _assert_same(_comparable(full), _comparable(merged))
    assert merged["failed_requests"] == int(fail)
    assert merged["status"] == ("completed_with_errors" if fail else "success")
    # not something an average of the shards would also have produced
    mean = sum(s["accuracy"] for s in shards) / n
    assert abs(mean - merged["accuracy"]) > 1e-5


def test_a_paloma_domain_in_one_shard_counts_once_in_the_macro_mean(run):
    shards = _shards(run, "paloma", 2)
    assert "c4_en" in shards[0]["category_accuracy"]
    assert "c4_en" not in shards[1]["category_accuracy"]
    merged = merge_suite("paloma", shards)
    assert set(merged["category_accuracy"]) == set(PALOMA_DOMAINS)
    assert merged["category_accuracy"]["c4_en"] == shards[0]["category_accuracy"]["c4_en"]


@pytest.mark.parametrize("suite", SUITES)
def test_a_limited_run_states_the_unions_count(run, suite):
    # the limit applies within each shard, so 2 shards of 3 hold 6 items
    merged = merge_suite(suite, _shards(run, suite, 2, limit=3))
    assert merged["total_questions"] == merged["effective_n"] == 6
    assert merged["leaderboard_comparable"] is False
    reason = merged["leaderboard_comparable_reason"]
    assert reason.startswith("--eval-limit subset (6 ") and reason.count("--eval-limit") == 1


@pytest.mark.parametrize("suite", SUITES)
def test_a_merge_keeps_what_the_union_cannot_restate(run, suite):
    shards = _shards(run, suite, 2)
    stamped = "a reason the eval runner added; with a semicolon inside"
    shards[1]["leaderboard_comparable_reason"] += "; " + stamped
    shards[1]["temperature"] = 0.7
    merged = merge_suite(suite, shards)
    assert merged["leaderboard_comparable_reason"] == stamped
    assert set(merged["merge_unreconciled_fields"]) == {"temperature"}


@pytest.mark.parametrize("suite", SUITES)
def test_nothing_scored_merges_to_a_withheld_score(run, suite):
    # run_* raises when its first request fails, so the shards' traces are marked failed here
    from gbench.runners.eval_suites.vqa_common import mark_no_reply
    shards = _shards(run, suite, 2)
    for s in shards:
        for t in s["sample_traces"]:
            t.update(loglikelihood=None, scored_tokens=0)
            mark_no_reply(t, "FAILED", "HTTP 500")
        s.update(accuracy=None, correct_answers=0, failed_requests=len(s["sample_traces"]))
    merged = merge_suite(suite, shards)
    assert merged["accuracy"] is None
    assert merged["correct_answers"] == merged["effective_n"] == 0
    assert set(merged["headline_metrics"].values()) == {None}
    assert merged["category_accuracy"] == {} if suite in ("paloma", "bbh") else (
        "category_accuracy" not in merged)
    assert merged["status"] == "failed"
    assert merged["accuracy_withheld_reason"] == merged["status_reason"]


@pytest.mark.parametrize("suite", SUITES)
def test_an_empty_shard_changes_nothing(run, suite):
    full = run(suite)
    # the documented row of an empty shard (base._run_suite_async)
    reason = "empty shard 2/2: no item"
    empty = {"eval_name": suite, "total_questions": 0, "correct_answers": 0,
             "failed_requests": 0, "scoring_excluded": 0, "accuracy": None,
             "accuracy_withheld_reason": reason, "category_accuracy": {}, "sample_traces": [],
             "status": "success", "status_reason": reason, "empty_shard": True, "shard": "2/2",
             "leaderboard_comparable": False, "leaderboard_comparable_reason": reason,
             "eval_limit_plan": dict(full["eval_limit_plan"], samples=0, generations=0)}
    for shards in ([dict(full, shard="1/2"), empty], [empty, dict(full, shard="1/2")]):
        _assert_same(_comparable(full), _comparable(merge_suite(suite, shards)))


@pytest.mark.parametrize("suite", SUITES)
def test_overlapping_shards_are_refused(run, suite):
    shards = _shards(run, suite, 2)
    shards[1]["sample_traces"].append(copy.deepcopy(shards[0]["sample_traces"][0]))
    with pytest.raises(MergeError, match="the shards overlap"):
        merge_suite(suite, shards)


def _write(root, results):
    for r in results:
        d = root / f"node-{r['shard'].split('/')[0]}"
        d.mkdir(exist_ok=True)
        (d / f"eval_{r['eval_name']}_m_hf.json").write_text(json.dumps(r))
    return sorted(root.glob("node-*"))


def test_a_whole_run_merges_with_an_ordinary_suite(run, tmp_path):
    suites = (*SUITES, "triviaqa")
    dirs = _write(tmp_path, [s for suite in suites for s in _shards(run, suite, 2)])
    written = merge_runs(dirs, tmp_path / "out")
    assert sorted(p.name for p in written) == sorted(f"eval_{s}_m_hf.json" for s in suites)
    for suite in suites:
        merged = json.loads((tmp_path / "out" / f"eval_{suite}_m_hf.json").read_text())
        assert merged["accuracy"] == pytest.approx(run(suite)["accuracy"], abs=1e-6)


@pytest.mark.parametrize("break_it, message", [
    (lambda s: s.pop(), "missing shard"),
    (lambda s: s[1].update(status="failed"), "re-run it before merging"),
], ids=["missing", "failed"])
def test_an_incomplete_run_is_still_refused(run, tmp_path, break_it, message):
    shards = _shards(run, "wikitext", 2)
    break_it(shards)
    with pytest.raises(MergeError, match=message):
        merge_runs(_write(tmp_path, shards), tmp_path / "out")
    assert not (tmp_path / "out").exists()
