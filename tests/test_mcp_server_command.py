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

"""The gbench-mcp command (gbench/mcp_server/__main__.py)."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

import gbench
from gbench.mcp_server.__main__ import main

REPO = Path(__file__).resolve().parents[1]


def test_the_console_script_starts_the_command():
    with open(REPO / "pyproject.toml", "rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    assert scripts["gbench-mcp"] == f"{main.__module__}:main"


def test_the_version_is_gbenchs(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip().endswith(gbench.__version__)


def test_without_the_sdk_it_says_what_to_install(monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "gbench.mcp_server.server", False)
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    assert main([]) == 2
    captured = capsys.readouterr()
    assert 'pip install "gbench[mcp]"' in captured.err
    assert captured.out == "", "stdout belongs to the protocol"


async def test_it_serves_over_stdio(tmp_path):
    pytest.importorskip("mcp")
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters, stdio_client

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "summary.json").write_text('{"models": []}')
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "gbench.mcp_server", "--results-dir", str(tmp_path)],
        env={"PYTHONPATH": str(REPO)},
    )
    async with Client(stdio_client(server)) as client:
        runs = await client.call_tool("list_runs", {})
        suites = await client.call_tool("list_benchmarks", {})
    assert json.loads(runs.content[0].text)["runs"][0]["run_id"] == "a"
    assert json.loads(suites.content[0].text)["total"] > 100
