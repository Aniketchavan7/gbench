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

"""The gbench-mcp server: four read-only tools over stdio."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

import gbench
from gbench.mcp_server import catalog
from gbench.mcp_server.results import KEY_PATTERN, Results
from gbench.utils.redaction import REDACTED, is_secret_env_name, redact_secrets

INSTRUCTIONS = """\
Read-only access to gBench: its benchmark catalog, and the results of the runs
in one local directory. Nothing here starts a run.

- Report a score with its run_id and scaffold_id (in its provenance, else in
  the run's conditions), and read higher_is_better: for some metrics lower is
  better.
- A metric whose value is null was withheld; withheld_reason says why. It is
  never a score of 0, and a record with failed true is a harness problem, not
  a verdict on the model.
- Rank results only when compare_runs says comparable is true. Otherwise name
  the divergences.
- leaderboard_comparable false means the number cannot be put next to a
  published one; its reason says why.
"""

#: The benchmark_type values of summary.json records (scaffold.Pillar).
BenchmarkType = Literal[
    "eval",
    "golden",
    "quality",
    "serving",
    "serving_multimodal",
    "throughput",
    "throughput_multimodal",
    "stress_test",
    "stress_test_multimodal",
    "specdec",
]
TypeFilter = Annotated[
    Optional[BenchmarkType], Field(description="Only results of this type.")
]
SuiteFilter = Annotated[
    Optional[str], Field(description="Only results of this eval suite.")
]

_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


# A saved run may contain credentials from a different host or session.
_ASSIGNMENT = re.compile(
    r"""(?P<quote>["']?)\b(?P<name>[A-Za-z_]\w*)(?P=quote)[ \t]*=[ \t]*"""
)
# A value may mix bare and quoted fragments. Mask to the end of the line
# if the saved diagnostic cut off a quoted fragment.
_VALUE = re.compile(
    r"""(?:[^\s'"]+|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|['"][^\r\n]*)+"""
)
_TOKEN = re.compile(
    r"(\bbearer[ \t]+)[a-z0-9._~+/-]+=*|" + KEY_PATTERN.pattern,
    re.IGNORECASE,
)


def _redact_text(text: str) -> str:
    if (
        "=" not in text
        and "-" not in text
        and " " not in text
        and "\t" not in text
    ):
        return text
    text = _TOKEN.sub(r"\1" + REDACTED, text)
    if "=" in text:
        parts: List[str] = []
        end = 0
        for match in _ASSIGNMENT.finditer(text):
            if match.start() < end or not is_secret_env_name(match["name"]):
                continue
            value = _VALUE.match(text, match.end())
            if not value:
                continue
            # Token counts in diagnostics are metrics, not credentials.
            if (
                match["name"].lower().endswith("_tokens")
                and value[0].rstrip(",;").isdigit()
            ):
                continue
            parts.extend((text[end : match.end()], REDACTED))
            end = value.end()
        if end:
            text = "".join(parts) + text[end:]
    return text


def _redact_response(value: Any) -> Any:
    """Mask credential patterns without modifying cached catalog data."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, (list, tuple)):
        return [_redact_response(item) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = _redact_text(key) if isinstance(key, str) else key
            candidate = name
            count = 1
            while candidate in out:
                count += 1
                candidate = f"{name}#{count}"
            out[candidate] = _redact_response(item)
        return out
    return value


def _answer(
    call: Callable[..., Dict[str, Any]], **kwargs: Any
) -> Dict[str, Any]:
    """The result without credentials; a bad argument is a tool error."""
    try:
        answer: Dict[str, Any] = _redact_response(
            redact_secrets(call(**kwargs))
        )
    except ValueError as exc:
        raise ToolError(_redact_text(redact_secrets(str(exc)))) from None
    return answer


def build_server(results_dir: Path | str) -> MCPServer:
    """The server, its tools bound to one results directory."""
    results = Results(results_dir)
    server = MCPServer(
        name="gbench",
        title="gBench",
        version=gbench.__version__,
        instructions=INSTRUCTIONS,
    )

    @server.tool(annotations=_READ_ONLY)
    def list_benchmarks(
        pillar: Annotated[
            Optional[str],
            Field(description="Part of a pillar's name, such as 'coding'."),
        ] = None,
        query: Annotated[
            Optional[str],
            Field(description="Part of a suite's name or category."),
        ] = None,
        names: Annotated[
            Optional[List[str]], Field(description="Exact suite names.")
        ] = None,
        detail: Annotated[
            bool,
            Field(description="Describe every suite without a filter."),
        ] = False,
    ) -> Dict[str, Any]:
        """List the eval suites gBench can run.

        Without arguments, the suite names by pillar. With a filter, each
        suite with what it requires, its license tier and its guide.
        """
        return _answer(
            catalog.list_benchmarks,
            pillar=pillar,
            query=query,
            names=names,
            detail=detail,
        )

    @server.tool(annotations=_READ_ONLY)
    def list_runs(
        model: Annotated[
            Optional[str], Field(description="Part of a model's name.")
        ] = None,
        suite: Annotated[
            Optional[str],
            Field(description="An eval suite the run completed or failed."),
        ] = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> Dict[str, Any]:
        """List the runs in the results directory, newest first."""
        return _answer(
            results.list_runs,
            model=model,
            suite=suite,
            limit=limit,
            offset=offset,
        )

    @server.tool(annotations=_READ_ONLY)
    def get_run_summary(
        run_id: Annotated[str, Field(description="A run_id of list_runs.")],
        benchmark_type: TypeFilter = None,
        name: SuiteFilter = None,
    ) -> Dict[str, Any]:
        """One run's results, failures included: metrics and provenance."""
        return _answer(
            results.get_run_summary,
            run_id=run_id,
            benchmark_type=benchmark_type,
            name=name,
        )

    @server.tool(annotations=_READ_ONLY)
    def compare_runs(
        run_ids: Annotated[
            List[str],
            Field(
                min_length=2,
                max_length=10,
                description="Different run_ids of list_runs.",
            ),
        ],
        benchmark_type: TypeFilter = None,
        name: SuiteFilter = None,
    ) -> Dict[str, Any]:
        """Say whether runs are comparable and put their results side by side.

        One row per configuration, one cell per result. The filters narrow the
        rows; comparable and divergences always judge the whole runs.
        """
        return _answer(
            results.compare_runs,
            run_ids=run_ids,
            benchmark_type=benchmark_type,
            name=name,
        )

    return server
