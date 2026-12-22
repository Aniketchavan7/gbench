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

"""Drift checks for the benchmark-selection agent skill.

The skill names suite IDs, flags, paths and registry facts. These tests check each one against
the registry, the CLI parser and the docs, so a renamed suite, a removed flag or a changed group
fails here instead of misleading an agent. No plugin is loaded: plugin discovery is replaced by a
stub that fails the test if it is called where the skill says it is not.
"""

import re
import types
from pathlib import Path

import pytest

from gbench.cli import _handle_list, create_parser

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / ".agents" / "skills" / "gbench-benchmark-selection"
SKILL = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")

#: Flags the skill names that belong to vLLM, not to gBench.
VLLM_FLAGS = {"--max-logprobs"}

#: Backticked lowercase identifiers in the skill that are not suite IDs. A new identifier must be
#: added here or be a registered suite, so a typo in a suite ID cannot pass as prose.
NON_SUITE_TOKENS = {
    "all", "safety", "pt", "audio", "plugins", "evals", "pillars", "golden",
    "scaffold_id", "subject_id", "leaderboard_comparable", "leaderboard_comparable_reason",
    "match_served_model", "_handle_list", "create_parser", "accuracy", "gbench",
    "discover_and_register_plugins",
}

_CODE = re.compile(r"`([^`\n]+)`")


def _code_spans(text):
    return _CODE.findall(text)


def _skill_readme_line():
    lines = [line for line in README.splitlines() if "gbench-benchmark-selection" in line]
    assert len(lines) == 1, "README should have exactly one entry for the skill"
    return lines[0]


def _option_strings():
    parser = create_parser()
    return {s for a in parser._actions for s in a.option_strings}, parser


def _frontmatter():
    m = re.match(r"^---\n(.*?)\n---\n", SKILL, re.S)
    assert m, "SKILL.md must start with YAML frontmatter"
    fields = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


@pytest.fixture
def no_plugin_loading(monkeypatch):
    """Replace plugin discovery with a recorder; a test asserts on the calls."""
    calls = []

    def fake(paths=None):
        calls.append(paths)
        return {}

    import gbench.runners.eval_suites as eval_suites
    import gbench.runners.eval_suites.loader as loader
    monkeypatch.setattr(loader, "discover_and_register_plugins", fake)
    monkeypatch.setattr(eval_suites, "discover_and_register_plugins", fake)
    monkeypatch.delenv("GBENCH_EVAL_PLUGINS_PATH", raising=False)
    return calls


def test_frontmatter_names_the_directory():
    fields = _frontmatter()
    assert fields.get("name") == SKILL_DIR.name
    assert 0 < len(fields.get("description", "")) <= 1024


def test_every_flag_is_a_gbench_option():
    options, _ = _option_strings()
    for text in (SKILL, _skill_readme_line()):
        for flag in set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text)):
            if flag in VLLM_FLAGS:
                assert flag not in options, f"{flag} is now a gBench flag; update VLLM_FLAGS"
                continue
            assert flag in options, f"skill names {flag}, which create_parser() does not define"


def test_list_values_and_eval_groups_match_the_parser():
    from gbench.runners.evals import EVAL_META_TARGETS
    _, parser = _option_strings()
    list_choices = next(a.choices for a in parser._actions if "--list" in a.option_strings)
    for value in re.findall(r"gbench --list (\w+)", SKILL):
        assert value in list_choices
    groups = set(re.findall(r"`(all|safety|pt|audio|plugins)`", SKILL))
    assert groups == set(EVAL_META_TARGETS), "the skill should name every --evals group"


def test_backticked_identifiers_are_suites_or_known_terms():
    from gbench.runners.eval_suites import SUITES
    for span in _code_spans(SKILL):
        if re.fullmatch(r"[a-z_][a-z0-9_]*", span):
            assert span in SUITES or span in NON_SUITE_TOKENS, (
                f"`{span}` is neither a registered suite nor a known term")


def test_suite_links_in_readme_are_registered_and_documented():
    from gbench.runners.eval_suites import SUITES
    for suite, path in re.findall(r"\[`([a-z0-9_]+)`\]\((docs/evals/[^)]+)\)", _skill_readme_line()):
        assert suite in SUITES
        assert (ROOT / path).is_file()


def test_named_paths_exist():
    for span in _code_spans(SKILL) + _code_spans(_skill_readme_line()):
        if "<" in span or " " in span or span.startswith("--"):
            continue
        if re.search(r"\.(md|py)$", span) or span.endswith("/"):
            if span in ("plugins/", "gbench/plugins/", ".claude/skills/", ".agents/skills/"):
                continue  # directories the user may create; their role is tested below
            assert (ROOT / span).exists(), f"skill names {span}, which does not exist"


def test_named_registry_symbols_exist():
    import gbench.cli as cli
    import gbench.core.config as config
    import gbench.runners.eval_suites as eval_suites
    import gbench.runners.evals as evals
    import gbench.smoke as smoke
    for module, name in [
        (evals, "BUILTIN_PILLARS"), (evals, "EVAL_META_TARGETS"), (evals, "NAMED_ONLY_SUITES"),
        (eval_suites, "SUITES"), (eval_suites, "TOOL_CALLING_SUITES"),
        (smoke, "GEMINI_SUITES"), (config, "match_served_model"), (cli, "create_parser"),
    ]:
        assert hasattr(module, name), f"{module.__name__}.{name} is gone"


def test_pillar_and_group_semantics():
    from gbench.runners import evals
    assert "nine pillars" in SKILL and len(evals.BUILTIN_PILLARS) == 9
    assert not set(evals.builtin_all_suites()) & set(evals.NAMED_ONLY_SUITES)
    assert set(evals.SAFETY_META_EXCLUDED) == {"cybergym"}
    assert "cybergym" not in evals.builtin_safety_suites()


def test_prerequisite_claims_match_the_registry():
    from gbench.runners.eval_suites import SANDBOXED_SUITES, TOOL_CALLING_SUITES
    from gbench.runners.eval_suites.licenses import SUITE_LICENSES
    from gbench.runners.evals import builtin_pt_suites
    from gbench.smoke import GEMINI_SUITES, LOGPROB_SUITES
    env_doc = (ROOT / "docs/environment-variables.md").read_text(encoding="utf-8")
    suites_doc = (ROOT / "docs/eval-suites.md").read_text(encoding="utf-8")
    docker_doc = (ROOT / "docs/evals/docker-sandboxes.md").read_text(encoding="utf-8")

    # Log-likelihood suites and the vLLM flag mmlu needs.
    assert {"mmlu", "wmdp"} <= set(LOGPROB_SUITES)
    assert "--max-logprobs 100" in suites_doc
    # Judge keys; GEMINI_SUITES is not the complete list of judged suites.
    assert "GEMINI_API_KEYS" in env_doc
    for judged in ("xstest", "harmbench"):
        assert judged not in GEMINI_SUITES, f"{judged} joined GEMINI_SUITES; update the skill"
        row = next(line for line in suites_doc.splitlines() if f"| `{judged}` |" in line)
        assert "Gemini judge" in row
    # Host code execution under bubblewrap.
    sandbox_row = next(line for line in env_doc.splitlines() if "`GBENCH_SANDBOX`" in line)
    for suite in ("codeforces", "cruxeval", "lcb", "scicode"):
        assert f"`{suite}`" in sandbox_row
    # Worked examples.
    # lcb: no tools, no judge; its grader is the bubblewrap jail, not Docker. SANDBOXED_SUITES
    # lists suites bounded by --sandboxes, bubblewrap ones included, so it is no Docker marker.
    assert "lcb" not in TOOL_CALLING_SUITES | GEMINI_SUITES
    assert "lcb" in SANDBOXED_SUITES
    lcb_doc = (ROOT / "docs/evals/lcb.md").read_text(encoding="utf-8")
    assert "bubblewrap" in lcb_doc and "docker" not in lcb_doc.lower()
    assert "`swe_bench_pro`" in docker_doc
    assert SUITE_LICENSES["mmmu_pro"].license_id == "apache-2.0"
    assert "Apache-2.0" in SKILL
    assert "wmdp" in builtin_pt_suites()


def test_comparability_terms_are_documented():
    results = (ROOT / "docs/results.md").read_text(encoding="utf-8")
    scaffold = (ROOT / "docs/scaffold-versioning.md").read_text(encoding="utf-8")
    assert "leaderboard_comparable_reason" in results
    exit_two = next(line for line in results.splitlines() if line.startswith("| `2` |"))
    for status in ("INFRA REQUIRED", "ERROR", "TIMEOUT"):
        assert status in exit_two
    assert "`subject_id` moved, `scaffold_id` held" in scaffold


def test_read_only_listings_load_no_plugin(no_plugin_loading, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plugins").mkdir()
    for what in ("evals", "pillars", "golden"):
        assert _handle_list(types.SimpleNamespace(list_what=what, eval_plugins_dir=None)) == 0
    assert no_plugin_loading == []


def test_list_all_loads_plugins_from_the_working_directory(no_plugin_loading, capsys, tmp_path,
                                                           monkeypatch):
    """The skill warns that --list all executes plugins found under the working directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plugins").mkdir()
    assert _handle_list(types.SimpleNamespace(list_what="all", eval_plugins_dir=None)) == 0
    assert no_plugin_loading == [["plugins"]]


def _list_plugins_paragraph():
    paragraphs = [p for p in SKILL.split("\n\n") if "--list-plugins" in p]
    assert len(paragraphs) == 1, "the skill should warn about --list-plugins in one paragraph"
    return " ".join(paragraphs[0].split())


def test_skill_warns_that_list_plugins_executes_files():
    """--list-plugins is not in the safe list, and the skill says why."""
    safe_list = SKILL.split("These commands print and exit", 1)[1].split("\n\n")[1]
    assert "--list-plugins" not in safe_list
    warning = _list_plugins_paragraph()
    for claim in ("imports, and so executes", "recursively", "GBENCH_EVAL_PLUGINS_PATH",
                  "skips only", "PATH is required", "Never run it"):
        assert claim in warning, f"--list-plugins warning lost: {claim!r}"
    _, parser = _option_strings()
    action = next(a for a in parser._actions if "--list-plugins" in a.option_strings)
    assert action.const is None, "--list-plugins should require an explicit PATH"


@pytest.fixture
def plugin_canaries(tmp_path, monkeypatch):
    """An isolated fixture: inert files that only record that they were imported.

    top_canary.py and a/b/deep_canary.py are loaded; the others carry names the loader skips
    (the skip list the skill states), so an exact match on what ran also checks that list.
    """
    import sys
    import gbench.runners.eval_suites.loader as loader
    root = tmp_path / "fixture"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    marker = tmp_path / "executed.txt"
    body = ("from pathlib import Path\n"
            "with open({m!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write(Path(__file__).name + '\\n')\n")
    (root / "top_canary.py").write_text(body.format(m=str(marker)), encoding="utf-8")
    (nested / "deep_canary.py").write_text(body.format(m=str(marker)), encoding="utf-8")
    for skipped in ("_private_canary.py", "test_canary.py", "dataset_utils.py",
                    ".hidden/hidden_canary.py", "__skipped__/dunder_canary.py"):
        (root / skipped).parent.mkdir(parents=True, exist_ok=True)
        (root / skipped).write_text(body.format(m=str(marker)), encoding="utf-8")
    monkeypatch.delenv("GBENCH_EVAL_PLUGINS_PATH", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(loader, "CUSTOM_PILLARS", dict(loader.CUSTOM_PILLARS))
    yield root, marker
    for name in ("gbench_custom_top_canary", "gbench_custom_deep_canary"):
        sys.modules.pop(name, None)


def _executed(marker):
    return sorted(marker.read_text(encoding="utf-8").split()) if marker.exists() else []


def test_list_plugins_requires_path_and_executes_files_under_dot(plugin_canaries, monkeypatch,
                                                                  capsys):
    """Backs the skill's warning: PATH is required, and passing '.' executes files under cwd."""
    from gbench.cli import main
    root, marker = plugin_canaries
    monkeypatch.chdir(root)
    with pytest.raises(SystemExit) as exc:
        main(["--list-plugins"])
    assert exc.value.code == 2
    assert _executed(marker) == []
    assert main(["--list-plugins", "."]) == 0
    assert _executed(marker) == ["deep_canary.py", "top_canary.py"]


def test_list_plugins_executes_files_under_an_explicit_path(plugin_canaries, monkeypatch, capsys,
                                                             tmp_path):
    from gbench.cli import main
    root, marker = plugin_canaries
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main(["--list-plugins", str(root / "a")]) == 0
    assert _executed(marker) == ["deep_canary.py"]


def test_eval_provenance_loads_no_plugin(no_plugin_loading, capsys):
    from gbench.cli import main
    assert main(["--eval-provenance"]) == 0
    assert no_plugin_loading == []


def test_dry_run_does_not_contact_a_remote_endpoint():
    import inspect
    import gbench.cli as cli
    source = re.sub(r'"\s*\n\s*"', "", inspect.getsource(cli))
    assert "dry run: not contacting it" in source
