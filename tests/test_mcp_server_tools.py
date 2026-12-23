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

"""gbench-mcp's tools, called through the MCP SDK."""

from __future__ import annotations

import json
import typing
from pathlib import Path
from typing import Any, Dict

import pytest

pytest.importorskip("mcp")

from mcp.client import Client  # noqa: E402

from gbench.core.scaffold import Pillar  # noqa: E402
from gbench.mcp_server.server import BenchmarkType, build_server  # noqa: E402


def _run(root: Path, run_id: str, accuracy: float) -> None:
    record = {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "model_name": "org/model-a",
        "accuracy": accuracy,
        "status": "success",
        "scaffold_id": "sc_1",
    }
    (root / run_id).mkdir()
    (root / run_id / "summary.json").write_text(
        json.dumps({"models": [record], "failures": []}), encoding="utf-8"
    )


async def _call(root: Path, tool: str, **arguments: Any) -> Any:
    async with Client(build_server(root)) as client:
        return await client.call_tool(tool, arguments)


def _answer(result: Any) -> Dict[str, Any]:
    """The JSON a client reads: SDK releases wrap structured_content apart."""
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


async def test_every_tool_is_read_only_and_described(tmp_path):
    async with Client(build_server(tmp_path)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "list_benchmarks",
        "list_runs",
        "get_run_summary",
        "compare_runs",
    }
    for tool in tools.values():
        assert tool.description, tool.name
        assert tool.annotations.read_only_hint is True, tool.name
        assert tool.annotations.destructive_hint is False, tool.name


async def test_the_tools_answer_with_json(tmp_path):
    _run(tmp_path, "a", 71.0)
    _run(tmp_path, "b", 74.0)
    suites = _answer(await _call(tmp_path, "list_benchmarks", names=["mmlu"]))
    assert suites["benchmarks"][0]["requires"] == ["completions_logprobs"]
    listing = _answer(await _call(tmp_path, "list_runs", limit=1))
    assert listing["total"] == 2
    assert "results_dir" not in listing
    run = _answer(await _call(tmp_path, "get_run_summary", run_id="a"))
    assert run["records"][0]["metrics"][0]["value"] == 71.0
    both = _answer(await _call(tmp_path, "compare_runs", run_ids=["a", "b"]))
    for response in (suites, listing, run, both):
        assert str(tmp_path) not in json.dumps(response)
    assert both["comparable"] is True
    assert len(both["rows"][0]["cells"]) == 2


@pytest.mark.parametrize(
    "tool, arguments, says",
    [
        ("get_run_summary", {"run_id": "nope"}, "list_runs gives the run ids"),
        ("compare_runs", {"run_ids": ["a"]}, "run_ids"),
        ("list_runs", {"limit": 0}, "limit"),
        ("list_benchmarks", {"names": ["gsm8"]}, "similar names: gsm8k"),
    ],
)
async def test_a_bad_argument_is_a_tool_error(tmp_path, tool, arguments, says):
    result = await _call(tmp_path, tool, **arguments)
    assert result.is_error
    assert says in result.content[0].text


async def test_reading_writes_nothing(tmp_path):
    _run(tmp_path, "a", 71.0)
    _run(tmp_path, "b", 74.0)
    before_paths = sorted(tmp_path.rglob("*"))
    before_contents = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in before_paths
        if path.is_file()
    }
    await _call(tmp_path, "list_runs")
    await _call(tmp_path, "compare_runs", run_ids=["a", "b"])
    after_paths = sorted(tmp_path.rglob("*"))
    after_contents = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in after_paths
        if path.is_file()
    }
    assert after_paths == before_paths
    assert after_contents == before_contents


async def test_run_responses_hide_paths_and_redact_credentials(tmp_path):
    _run(tmp_path, "a", 71.0)
    record_path = tmp_path / "a" / "summary.json"
    data = json.loads(record_path.read_text(encoding="utf-8"))
    data["models"][0]["error"] = "OPENAI_API_KEY=sk-test-secret-1234567890"
    record_path.write_text(json.dumps(data), encoding="utf-8")
    result = await _call(tmp_path, "get_run_summary", run_id="a")
    payload = json.dumps(_answer(result))
    assert str(tmp_path) not in payload
    assert "sk-test-secret-1234567890" not in payload


@pytest.mark.parametrize(
    "message, secret",
    [
        ("OTHER_API_KEY=remote-credential", "remote-credential"),
        ('DB_PASSWORD = "two words"', "two words"),
        ("OTHER_TOKEN='other session'", "other session"),
        ("Authorization: bEaReR abc.def+/==", "abc.def"),
        ("failure: sk-example-1234567890", "sk-example-1234567890"),
        ("task_sk-example-1234567890", "sk-example-1234567890"),
        ("DB_PASSWORD=123456", "123456"),
        ('OTHER_API_KEY=""remote-credential', "remote-credential"),
        ('"OTHER_API_KEY"="quoted-key"', "quoted-key"),
        ("OTHER_TOKEN=prefix'with spaces'tail", "tail"),
        ('DB_PASSWORD="truncated credential', "truncated credential"),
    ],
)
async def test_saved_credentials_are_masked(tmp_path, message, secret):
    _run(tmp_path, "a", 71.0)
    _run(tmp_path, "b", 74.0)
    path = tmp_path / "a" / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["models"][0]["error"] = message
    original = json.dumps(data)
    path.write_text(original, encoding="utf-8")
    for tool, args in [
        ("get_run_summary", {"run_id": "a"}),
        ("compare_runs", {"run_ids": ["a", "b"]}),
    ]:
        result = await _call(tmp_path, tool, **args)
        assert "[REDACTED]" in json.dumps(_answer(result))
        assert secret not in result.model_dump_json()
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "name", ["sk-example-1234567890", "task_sk-example-1234567890"]
)
async def test_masked_run_id_works_across_tools(tmp_path, name):
    _run(tmp_path, name, 71.0)
    _run(tmp_path, "b", 74.0)
    listing = _answer(await _call(tmp_path, "list_runs"))
    assert name not in json.dumps(listing)
    (alias,) = [r["run_id"] for r in listing["runs"] if r["run_id"] != "b"]
    # A new directory with that exact name must not take over the saved ID.
    _run(tmp_path, alias, 89.0)
    updated = _answer(await _call(tmp_path, "list_runs"))
    assert len({r["run_id"] for r in updated["runs"]}) == 3
    run = _answer(await _call(tmp_path, "get_run_summary", run_id=alias))
    assert run["run_id"] == alias
    assert run["records"][0]["metrics"][0]["value"] == 71.0
    both = _answer(await _call(tmp_path, "compare_runs", run_ids=[alias, "b"]))
    assert both["run_ids"] == [alias, "b"]
    assert name not in json.dumps(both)


async def test_tool_error_masks_unknown_credentials(tmp_path):
    token = "sk-example-1234567890"
    result = await _call(tmp_path, "list_benchmarks", names=[token])
    assert result.is_error
    assert token not in result.model_dump_json()
    assert "[REDACTED]" in result.content[0].text


async def test_preserve_benchmark_text_and_known_redactions(tmp_path):
    _run(tmp_path, "a", 71.0)
    path = tmp_path / "a" / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    message = "max_tokens=128 model=org/sk-small HF_TOKEN=[REDACTED]"
    data["models"][0]["error"] = message
    path.write_text(json.dumps(data), encoding="utf-8")
    result = await _call(tmp_path, "get_run_summary", run_id="a")
    assert message in json.dumps(_answer(result))


def test_the_type_filter_offers_every_pillar():
    stamped = {"eval" if p is Pillar.EVALS else p.value for p in Pillar}
    assert set(typing.get_args(BenchmarkType)) == stamped
