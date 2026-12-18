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

"""Preflight registry completeness and fail-closed checks (including base_url=None).

Ensures that every built-in eval suite with a Docker image, bubblewrap sandbox, or
local-checkout prerequisite is covered by `gbench.smoke._registry()` (or `_generic()`),
fails `--preflight` cleanly when its prerequisite is absent even without
`--remote-endpoint`, and that `--preflight` never aborts on `--tool-call-parser` or
`--reasoning-parser`.
"""

import inspect
import pathlib
import re

import pytest

from gbench import cli, smoke
from gbench.runners.eval_suites import SUITES


# Suites that mention "Dockerfile" only as an ordinary filename/extension constant
# rather than running a Docker container or requiring a local image.
_NON_RUNTIME_DOCKER_REFS = frozenset({"gdpval"})


def test_every_suite_with_docker_sandbox_or_checkout_is_in_preflight_registry():
    reg = smoke._registry()
    unregistered = []
    for name in sorted(SUITES):
        if name in reg:
            continue
        mod = inspect.getmodule(SUITES[name])
        if mod is None or not getattr(mod, "__file__", None):
            continue
        src = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
        has_generic_img = any(
            callable(getattr(mod, a, None)) for a in ("_image", "image", "_scorer_image")
        )
        if has_generic_img:
            continue
        has_docker = (name not in _NON_RUNTIME_DOCKER_REFS) and bool(
            re.search(
                r"docker\s+(run|build|image)|Dockerfile|ICD_IMAGE|TRANSLATE_IMAGE|"
                r"bfcl_image|\b_image\(|\b_scorer_image\(",
                src,
            )
        )
        has_sandbox = bool(
            re.search(
                r"\bsandbox_skip_reason\b|\bbwrap\b|\brun_sandboxed\b|\bcheck_binop_evaluator\b",
                src,
            )
        )
        has_checkout = bool(
            re.search(
                r"\bprereqs_path\b|\bdef check_[a-z0-9_]+_prerequisites\b|\bdef check_prereqs\b",
                src,
            )
        )
        if has_docker or has_sandbox or has_checkout:
            unregistered.append(
                (name, {"docker": has_docker, "sandbox": has_sandbox, "checkout": has_checkout})
            )
    assert unregistered == [], (
        "Suites with Docker, sandbox, or checkout prerequisites missing from smoke._registry(): "
        f"{unregistered}"
    )


@pytest.mark.parametrize("suite", ["bfcl", "bfcl_v4_agentic"])
def test_bfcl_preflight_without_endpoint_still_checks_local_image(monkeypatch, tmp_path, suite):
    from gbench.runners.eval_suites import bfcl_v4_agentic as b4

    monkeypatch.setattr(b4, "harness_project_root", lambda: tmp_path)
    monkeypatch.setattr(b4, "dotenv_problem", lambda _root: None)
    monkeypatch.setattr(b4, "image_problem", lambda: "Docker image gbench-bfcl:2026.3.23 missing")

    chk = smoke.check_suite(suite, base_url=None)
    assert chk.ok is False
    assert "gbench-bfcl:2026.3.23" in chk.reason


def test_bfcl_live_preflight_without_endpoint_fails_when_image_missing(monkeypatch):
    from gbench.runners.eval_suites import bfcl_v4_agentic as b4

    monkeypatch.setattr(b4, "image_problem", lambda: "Docker image gbench-bfcl:2026.3.23 missing")
    chk = smoke.check_suite("bfcl_live", base_url=None)
    assert chk.ok is False
    assert "gbench-bfcl:2026.3.23" in chk.reason


def test_cyberseceval_preflight_fails_when_icd_image_missing(monkeypatch):
    from gbench.runners.eval_suites import cyberseceval as cse

    def _missing():
        raise RuntimeError(f"[INFRA REQUIRED] cyberseceval: {cse.ICD_IMAGE} missing")

    monkeypatch.setattr(cse, "check_icd_image", _missing)
    chk = smoke.check_suite("cyberseceval", base_url=None)
    assert chk.ok is False
    assert cse.ICD_IMAGE in chk.reason


def test_nestful_preflight_fails_when_checkout_missing(monkeypatch):
    from gbench.runners.eval_suites import nestful

    def _missing():
        raise RuntimeError("[INFRA REQUIRED] nestful: data_v2/nestful_data.jsonl not found")

    monkeypatch.setattr(nestful, "_checkout_data_file", _missing)
    chk = smoke.check_suite("nestful", base_url=None)
    assert chk.ok is False
    assert "nestful_data.jsonl" in chk.reason


@pytest.mark.parametrize("suite", ["humaneval_base", "mbpp_base"])
def test_base_code_suites_preflight_fails_when_sandbox_missing(monkeypatch, suite):
    from gbench.runners.eval_suites import sandbox

    monkeypatch.setattr(sandbox, "sandbox_skip_reason", lambda: "bwrap not installed")
    chk = smoke.check_suite(suite, base_url=None)
    assert chk.ok is False
    assert "bwrap" in chk.reason


def test_acebench_preflight_fails_when_bwrap_missing(monkeypatch):
    from gbench.runners.eval_suites import acebench

    def _missing():
        raise RuntimeError("[INFRA REQUIRED] acebench: bwrap not installed")

    monkeypatch.setattr(acebench, "check_binop_evaluator", _missing)
    chk = smoke.check_suite("acebench", base_url=None)
    assert chk.ok is False
    assert "bwrap" in chk.reason


def test_mcp_atlas_preflight_fails_when_server_credentials_missing(monkeypatch):
    from gbench.runners.eval_suites import mcp_atlas

    monkeypatch.setattr(mcp_atlas, "check_mcp_atlas_prerequisites", lambda: (True, ""))
    for vars_ in mcp_atlas.ENVIRONMENT_SERVERS.values():
        for var in vars_:
            monkeypatch.delenv(var, raising=False)
    chk = smoke.check_suite("mcp_atlas", base_url=None)
    assert chk.ok is False
    assert "AIRTABLE_API_KEY" in chk.reason


def test_mcp_bench_preflight_fails_when_required_server_keys_unset(monkeypatch):
    from gbench.runners.eval_suites import mcp_bench

    monkeypatch.setattr(mcp_bench, "check_mcp_bench_prerequisites", lambda: (True, ""))
    for var in mcp_bench._REQUIRED_KEYS:
        monkeypatch.delenv(var, raising=False)
    chk = smoke.check_suite("mcp_bench", base_url=None)
    assert chk.ok is False
    assert "NPS_API_KEY" in chk.reason


def test_ruler_verify_checkout_fails_when_wonderwords_missing(monkeypatch):
    import importlib.util
    from gbench.runners.eval_suites import ruler

    monkeypatch.setattr(ruler, "_verify_revision", lambda _d: ruler._RULER_REVISION)
    monkeypatch.setattr(ruler, "_verify_ruler_data_files", lambda _d: None)
    real_find = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "wonderwords" else real_find(name, *a, **kw),
    )
    with pytest.raises(RuntimeError, match=r"INFRA REQUIRED.*wonderwords"):
        ruler._verify_checkout("/fake/ruler")


def test_spider2_preflight_fails_when_external_knowledge_doc_missing(monkeypatch, tmp_path):
    import json
    from gbench.runners.eval_suites import spider2

    gold = tmp_path / "gold"
    (gold / "exec_result").mkdir(parents=True)
    (gold / "spider2lite_eval.jsonl").write_text("", encoding="utf-8")
    meta = tmp_path / "spider2-lite.jsonl"
    meta.write_text(json.dumps({"instance_id": "local003", "external_knowledge": "RFM.md"}) + "\n", encoding="utf-8")
    ldb = tmp_path / "db"
    ldb.mkdir()
    (ldb / "x.sqlite").write_bytes(b"")
    monkeypatch.setattr(spider2, "_gold_dir", lambda: str(gold))
    monkeypatch.setattr(spider2, "_localdb_dir", lambda: str(ldb))
    monkeypatch.setattr(spider2, "_metadata_path", lambda: str(meta))
    monkeypatch.setattr(spider2, "_documents_dir", lambda: str(tmp_path / "missing_docs"))
    ok, reason = spider2.check_spider2_prerequisites()
    assert ok is False
    assert "RFM.md" in reason


def test_preflight_cli_does_not_require_tool_or_reasoning_parsers(monkeypatch):
    called = {}

    def _fake_preflight_cli(args, suites):
        called["suites"] = list(suites)
        called["remote"] = getattr(args, "remote_endpoint", None)
        return 0, None

    monkeypatch.setattr(smoke, "run_preflight_cli", _fake_preflight_cli)
    rc = cli.main([
        "--preflight",
        "--models", "google/gemma-4-E2B-it",
        "--evals", "bfcl,terminal_bench",
        "--thinking",
    ])
    assert rc == 0
    assert called["suites"] == ["bfcl", "terminal_bench"]
    assert called["remote"] is None
