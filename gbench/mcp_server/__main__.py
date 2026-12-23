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

"""The gbench-mcp command (also python -m gbench.mcp_server)."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import gbench


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gbench-mcp",
        description="Read-only MCP server (stdio) over gBench's benchmark "
        "catalog and the runs in a results directory.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory gbench writes its runs to (default: ./results).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"gbench-mcp {gbench.__version__}",
    )
    args = parser.parse_args(argv)
    try:
        from gbench.mcp_server.server import build_server
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        # stdout belongs to the protocol.
        print(
            'gbench-mcp needs the MCP SDK: pip install "gbench[mcp]"',
            file=sys.stderr,
        )
        return 2
    build_server(args.results_dir).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
