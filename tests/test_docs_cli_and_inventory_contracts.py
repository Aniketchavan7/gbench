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

"""CI contract tests keeping docs/evals/*.md, toolchains.md, RESOURCES.md, smoke.md,
and results.md synchronized with the CLI parser, pillar registry, and Dockerfiles."""

import pathlib
import re
import shlex

from gbench import cli, smoke
from gbench.runners.evals import BUILTIN_PILLARS
from gbench.runners.eval_suites import canonical_sync as cs

REPO = pathlib.Path(__file__).resolve().parents[1]
DOCS_EVALS = REPO / "docs" / "evals"


def _iter_doc_gbench_commands():
    """Yield (rel_path, command_line, tokens) for every `gbench -...` command in docs/evals/*.md."""
    for md in sorted(DOCS_EVALS.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for match in re.finditer(r"```(?:bash|sh|shell)?\n(.*?)```", text, re.S):
            joined = re.sub(r"\\\n\s*", " ", match.group(1))
            for raw_line in joined.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if not re.match(r"^(?:[A-Z0-9_]+=\S+\s+)*gbench\s+-", line):
                    continue
                cmd_part = re.sub(r"^(?:[A-Z0-9_]+=\S+\s+)*gbench\b", "", line).strip()
                cmd_part = re.split(r"\s+(?:#|\||>|&&|;)", cmd_part)[0].strip()
                if not cmd_part:
                    continue
                toks = [t for t in shlex.split(cmd_part) if t != "..."]
                yield md.relative_to(REPO).as_posix(), line, toks


def test_docs_evals_cli_examples_parse_without_abbreviations_and_include_tokenizer():
    parser = cli.create_parser()
    parser.allow_abbrev = False
    valid_flags = set(parser._option_string_actions.keys())

    bad_flags = []
    missing_tokenizer = []
    for rel, line, toks in _iter_doc_gbench_commands():
        # Verify every flag token exists verbatim (catches abbreviations like --model)
        for tok in toks:
            if tok.startswith("-"):
                flag = tok.split("=", 1)[0]
                if flag not in valid_flags:
                    bad_flags.append((rel, flag, line))
        try:
            ns, unknown = parser.parse_known_args(toks)
        except SystemExit as exc:
            bad_flags.append((rel, f"parse exit {exc.code}", line))
            continue
        if unknown:
            bad_flags.append((rel, f"unknown={unknown}", line))
        if (
            getattr(ns, "remote_endpoint", None)
            and not getattr(ns, "tokenizer", None)
            and not getattr(ns, "preflight", False)
        ):
            missing_tokenizer.append((rel, line))

    assert bad_flags == [], f"Invalid CLI flags in docs/evals/*.md:\n{bad_flags}"
    assert missing_tokenizer == [], (
        f"--remote-endpoint examples missing --tokenizer in docs/evals/*.md:\n{missing_tokenizer}"
    )


def test_docs_evals_pillar_headers_match_builtin_pillars():
    suite_to_pillar = {
        k.lower(): p_title
        for p_title, keys in BUILTIN_PILLARS
        for k in keys
    }
    mismatches = []
    for md in sorted(DOCS_EVALS.glob("*.md")):
        suite = md.stem.lower()
        if suite not in suite_to_pillar:
            continue
        text = md.read_text(encoding="utf-8")
        match = re.search(
            r"(?im)^\s*(?:[*-]\s*)?(?:\*\*)?Pillar:?(?:\*\*)?:?\s*(.+)$", text
        )
        if not match:
            continue
        got = match.group(1).strip().strip("`* ").strip()
        exp = suite_to_pillar[suite]
        exp_short = re.sub(r"^\d+\.\s*", "", exp).lower()
        if exp_short not in got.lower() and exp.lower() not in got.lower():
            mismatches.append((md.name, got, exp))
    assert mismatches == [], f"Pillar header mismatches in docs/evals/*.md: {mismatches}"


def test_every_active_dockerfile_is_documented_in_toolchains():
    toolchains = (DOCS_EVALS / "toolchains.md").read_text(encoding="utf-8")
    dockerfiles = sorted(
        list((REPO / "docker").glob("*Dockerfile*"))
        + list((REPO / "gbench" / "docker").glob("*Dockerfile*"))
    )
    missing = []
    for df in dockerfiles:
        first_line = df.read_text(encoding="utf-8").splitlines()[0] if df.stat().st_size else ""
        if "no longer used" in first_line.lower():
            continue
        rel = df.relative_to(REPO).as_posix()
        if rel not in toolchains and df.name not in toolchains:
            missing.append(rel)
    assert missing == [], f"Active Dockerfiles missing from docs/evals/toolchains.md: {missing}"


def test_every_builtin_and_canonical_suite_is_listed_in_resources_md():
    resources = (REPO / "docs" / "RESOURCES.md").read_text(encoding="utf-8")
    bullet_text = "\n".join(
        line for line in resources.splitlines() if line.startswith("* **")
    ).lower()
    expected = (
        {k.lower() for _, keys in BUILTIN_PILLARS for k in keys}
        | {k.lower() for k in cs.CANONICAL_SYNC}
    ) - {"custom_jsonl"}
    assert "`custom_jsonl`" in resources
    missing = []
    for suite in sorted(expected):
        variants = (
            suite,
            suite.replace("_", " "),
            suite.replace("_", "-"),
            f"evals/{suite}.md",
        )
        if not any(v in bullet_text for v in variants):
            missing.append(suite)
    assert missing == [], f"Suites missing from docs/RESOURCES.md: {missing}"


def test_no_stale_max_output_tokens_required_claims_in_eval_docs():
    stale = []
    pat = re.compile(
        r"(--max-output-tokens[^.]{0,80}(?:required|requires|mandatory|must be passed|must pass|refuses)"
        r"|(?:required|requires|mandatory)[^.]{0,80}--max-output-tokens)",
        re.I,
    )
    for md in sorted(DOCS_EVALS.glob("*.md")):
        flat = " ".join(md.read_text(encoding="utf-8").split())
        for m in pat.finditer(flat):
            stale.append((md.name, m.group(0)))
    assert stale == [], f"Stale --max-output-tokens required claims in docs/evals/*.md: {stale}"


def test_smoke_md_and_results_md_cover_agent_suites_and_specdec_output():
    smoke_doc = (REPO / "docs" / "smoke.md").read_text(encoding="utf-8")
    missing_agents = [s for s in sorted(smoke.AGENT_SUITES) if s not in smoke_doc]
    assert missing_agents == [], f"AGENT_SUITES missing from docs/smoke.md: {missing_agents}"

    missing_preflight = [s for s in sorted(smoke._registry()) if s not in smoke_doc]
    assert missing_preflight == [], (
        f"smoke._registry() suites missing from docs/smoke.md: {missing_preflight}"
    )

    results_doc = (REPO / "docs" / "results.md").read_text(encoding="utf-8")
    assert "specdec_" in results_doc


def test_docs_have_no_removed_huggingface_cli_commands():
    """huggingface-hub 2.x removed huggingface-cli in favor of hf."""
    hits = []
    for md in sorted((REPO / "docs").rglob("*.md")):
        rel = md.relative_to(REPO).as_posix()
        for lineno, line in enumerate(
            md.read_text(encoding="utf-8").splitlines(), 1
        ):
            if "huggingface-cli" in line:
                # codeforces.md explicitly documents the deprecation.
                if rel == "docs/evals/codeforces.md" and "deprecated" in line:
                    continue
                hits.append(f"{rel}:{lineno}: {line.strip()}")
    assert hits == [], f"Replace huggingface-cli with hf: {hits}"


def test_docs_match_agent_max_tokens_and_per_task_network_suites():
    from gbench.runners.eval_suites.swe_agentic import AGENT_MAX_TOKENS_SUITES
    from gbench.utils.calibrate import PER_TASK_NETWORK_SUITES

    smoke_doc = (REPO / "docs" / "smoke.md").read_text(encoding="utf-8")
    m = re.search(
        r"\(`swe_agentic\.AGENT_MAX_TOKENS_SUITES`,\s*\d+ suites:([^)]*)\)",
        smoke_doc,
    )
    assert m is not None, "AGENT_MAX_TOKENS_SUITES list missing from smoke.md"
    section = m.group(1)
    missing_amt = [
        s for s in sorted(AGENT_MAX_TOKENS_SUITES) if s not in section
    ]
    assert missing_amt == [], (
        f"AGENT_MAX_TOKENS_SUITES missing from docs/smoke.md: {missing_amt}"
    )

    web_doc = (REPO / "docs" / "web-ui.md").read_text(encoding="utf-8")
    widx = web_doc.index("PER_TASK_NETWORK_SUITES")
    wsection = web_doc[widx:widx + 600]
    missing_net = [
        s for s in sorted(PER_TASK_NETWORK_SUITES) if s not in wsection
    ]
    assert missing_net == [], (
        f"PER_TASK_NETWORK_SUITES missing from docs/web-ui.md: {missing_net}"
    )
