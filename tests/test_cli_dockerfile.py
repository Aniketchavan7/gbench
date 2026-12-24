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

"""Contract tests for the client-only gBench CLI Dockerfile."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DOCKERFILE = REPO_ROOT / "deploy" / "Dockerfile.cli"
CLI_DOCKERIGNORE = REPO_ROOT / "deploy" / "Dockerfile.cli.dockerignore"
DEPLOYMENT_DOC = REPO_ROOT / "docs" / "deployment.md"
ROADMAP_DOC = REPO_ROOT / "docs" / "evals_roadmap.md"


def test_cli_dockerfile_exists_and_uses_client_only_contract():
    assert CLI_DOCKERFILE.is_file()
    assert CLI_DOCKERIGNORE.is_file()
    text = CLI_DOCKERFILE.read_text(encoding="utf-8")
    assert text.isascii()

    assert "FROM python:3.12-slim" in text
    assert 'ARG EXTRAS=""' in text
    assert "pip install --no-cache-dir ." in text
    assert 'pip install --no-cache-dir ".[${extras}]"' in text
    assert "USER gbench" in text
    assert 'VOLUME ["/results"]' in text
    assert 'ENTRYPOINT ["gbench"]' in text
    assert 'CMD ["--help"]' in text

    # Client-only image must not install heavy local-serving stacks.
    run_lines = [
        line.lower()
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
    ]
    body = "\n".join(run_lines)
    assert "vllm" not in body
    assert "torch" not in body


def test_cli_dockerignore_skips_heavy_and_frontend_paths():
    lines = {
        line.strip()
        for line in CLI_DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".git", ".venv", "results/", "tests/", "web/"):
        assert required in lines, f"Missing {required!r} in deploy/Dockerfile.cli.dockerignore"


def test_deployment_and_roadmap_docs_match_cli_dockerfile_contract():
    doc = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    assert doc.isascii()
    assert "deploy/Dockerfile.cli" in doc
    assert "--remote-endpoint" in doc
    assert "--build-arg EXTRAS=evals" in doc
    assert "--results-dir /results" in doc
    assert "--max-output-tokens" in doc
    assert "--output-dir" not in doc

    roadmap = ROADMAP_DOC.read_text(encoding="utf-8")
    assert roadmap.isascii()
    assert "deploy/Dockerfile.cli" in roadmap
