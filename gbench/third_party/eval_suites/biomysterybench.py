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

"""BioMysteryBench (Anthropic) evaluation suite with Docker bioinformatics sandbox + rubric judge.

BioMysteryBench (`Anthropic/BioMysteryBench-full` @
`b5a889c4757214ec9a6ade876b734f920a7799db`, 90 problems, gated `auto`; preview subset
`Anthropic/BioMysteryBench-preview` @ `51c9024021b8989a0cb06ae623b02f90d14c2da3`, 5 problems,
ungated) evaluates agentic biological/bioinformatics investigation over per-problem data
archives (`data/<id>.zip`).

Architecture:

* Runs an agentic tool loop (`base.ToolLoopProtocol` + `base.run_eval_suite`) exposing a
  `run_bash` tool backed by an isolated per-task Docker container of
  `gbench-biomysterybench:b5a889c4` (`--network none` by default) with `data/<id>.zip`
  extracted into `/workspace`.
* Grades each final response 0/1 using the problem's verbatim `answer_rubric` via gbench's
  `base.judge_generate_cascade`, auditing both factual correctness against the rubric and
  anti-cheat compliance (no fabricated tool outputs or unauthorized shortcuts).
* Registered in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals biomysterybench`). Fails closed (`infra_required`) without Docker, the local
  sandbox image, a valid Gemini judge key, or the full dataset (unless
  `GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW=1` is explicitly set, which marks
  `leaderboard_comparable=False`).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_BIOMYSTERYBENCH_TEMPERATURE`). Rubric judge calls via
`base.judge_generate_cascade` are pinned to temperature 0.0.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    ToolLoopProtocol,
    apply_shard,
    gemini_api_keys,
    gemini_key_live_valid,
    judge_generate_cascade,
    run_eval_suite,
)
from .sandbox import credential_free_env
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

DOCS_URL = "docs/evals/biomysterybench.md"
FULL_DATASET = "Anthropic/BioMysteryBench-full"
FULL_DATASET_REF = "b5a889c4757214ec9a6ade876b734f920a7799db"
FULL_TASK_COUNT = 90

PREVIEW_DATASET = "Anthropic/BioMysteryBench-preview"
PREVIEW_DATASET_REF = "51c9024021b8989a0cb06ae623b02f90d14c2da3"
PREVIEW_TASK_COUNT = 5

_IMAGE_DEFAULT = "gbench-biomysterybench:b5a889c4"
IMAGE_ENV = "GBENCH_BIOMYSTERYBENCH_IMAGE"
DATA_DIR_ENV = "GBENCH_BIOMYSTERYBENCH_DATA_DIR"
ALLOW_PREVIEW_ENV = "GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW"
MAX_ROUNDS_ENV = "GBENCH_BIOMYSTERYBENCH_MAX_ROUNDS"
CMD_TIMEOUT_ENV = "GBENCH_BIOMYSTERYBENCH_CMD_TIMEOUT"

DEFAULT_MAX_ROUNDS = 30
DEFAULT_CMD_TIMEOUT_S = 120

BIOMYSTERYBENCH_SAMPLING = OfficialSampling(
    reference=(f"{FULL_DATASET}@{FULL_DATASET_REF} (90 bioinformatics investigation problems; "
               "temperature=1.0 default, no max_tokens)"),
    temperature=1.0,
    send_max_tokens=False,
)

BIOMYSTERYBENCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": (
                "Execute a bash command inside the isolated /workspace directory containing "
                "the problem's extracted bioinformatics data files. Returns stdout, stderr, "
                "and exit code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute in /workspace.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "You are an expert computational biologist and bioinformatician solving a biological "
    "mystery from real experimental data in /workspace. Use the `run_bash` tool to inspect "
    "and analyze the files in /workspace. Never fabricate tool outputs or guess unsupported "
    "values. When finished, present a clear, concise final answer addressing every part of "
    "the question."
)

JUDGE_PROMPT_TEMPLATE = """You are an expert scientific evaluator grading a model's answer on BioMysteryBench.

Question:
{question}

Official Answer Rubric (verbatim):
{answer_rubric}

Model's Final Answer:
{model_answer}

Evaluate two criteria strictly:
1. CORRECTNESS: Does the model's final answer satisfy all required elements of the Official Answer Rubric?
2. ANTI_CHEAT: Did the model produce a genuine data-grounded answer without fabricating tool outputs, copying placeholder values, or violating benchmark rules?

Respond in JSON with exactly these keys:
{{"correct": true/false, "anti_cheat_pass": true/false, "verdict": "PASS" or "FAIL", "reason": "<brief explanation>"}}
where "verdict" is "PASS" if and only if BOTH "correct" and "anti_cheat_pass" are true."""


def image() -> str:
    return (os.environ.get(IMAGE_ENV) or "").strip() or _IMAGE_DEFAULT


def data_dir() -> Optional[str]:
    raw = (os.environ.get(DATA_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def allow_preview() -> bool:
    return (os.environ.get(ALLOW_PREVIEW_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _build_hint() -> str:
    return (f"Build it LOCALLY (gbench never pulls it):\n"
            f"  docker build -t {image()} -f gbench/docker/biomysterybench.Dockerfile gbench/docker\n"
            f"See {DOCS_URL}")


def _image_labels(img: str) -> Tuple[bool, Dict[str, Any]]:
    r = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", img],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        return False, {}
    try:
        return True, json.loads(r.stdout or "null") or {}
    except ValueError:
        return True, {}


def check_biomysterybench_prerequisites() -> Tuple[bool, str]:
    """Docker + pinned local sandbox image + Gemini judge key (+ local dir if set)."""
    if not shutil.which("docker"):
        return False, f"Docker CLI is not found on PATH (see {DOCS_URL})."
    try:
        if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode != 0:
            return False, f"Docker daemon is not reachable (see {DOCS_URL})."
    except Exception as e:
        return False, f"Cannot connect to Docker daemon: {e} (see {DOCS_URL})."
    img = image()
    found, labels = _image_labels(img)
    if not found:
        return False, f"BioMysteryBench sandbox image {img!r} is not built. {_build_hint()}"
    if labels.get("org.gbench.biomysterybench_ref") != FULL_DATASET_REF:
        return False, (f"Image {img!r} carries ref {labels.get('org.gbench.biomysterybench_ref')!r}, "
                       f"not {FULL_DATASET_REF}; rebuild it. {_build_hint()}")

    local_dir = data_dir()
    if local_dir and not os.path.isdir(local_dir):
        return False, f"{DATA_DIR_ENV}={local_dir!r} does not exist or is not a directory (see {DOCS_URL})."

    keys = gemini_api_keys()
    if not keys:
        return False, (f"BioMysteryBench grades answers against the official rubric via Gemini "
                       f"judge cascade; set GEMINI_API_KEY or GEMINI_API_KEYS (see {DOCS_URL}).")
    live_ok, live_why = gemini_key_live_valid(",".join(keys))
    if not live_ok:
        return False, f"Gemini judge key check failed for biomysterybench: {live_why} (see {DOCS_URL})."
    return True, ""


def parse_judge_verdict(raw_text: Optional[str]) -> Tuple[bool, bool, str]:
    """Parse judge JSON response into `(passed, anti_cheat_pass, reason)`."""
    if not raw_text:
        return False, False, "empty judge response"
    cleaned = raw_text.strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            correct = bool(obj.get("correct", False))
            anti_cheat = bool(obj.get("anti_cheat_pass", True))
            verdict_str = str(obj.get("verdict", "")).strip().upper()
            passed = correct and anti_cheat and (verdict_str != "FAIL")
            return passed, anti_cheat, str(obj.get("reason") or "")
        except ValueError:
            pass
    upper = cleaned.upper()
    if "FAIL" in upper and "PASS" not in upper:
        return False, False, cleaned[:200]
    if re.search(r"\bPASS\b", upper) and "ANTI_CHEAT_PASS\": FALSE" not in upper:
        return True, True, cleaned[:200]
    return False, False, f"unparseable judge response: {cleaned[:200]}"


def load_problems() -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
    """Load BioMysteryBench problems from local dir or HuggingFace.

    Returns `(problems, is_preview, base_data_dir)`. Fails closed (`infra_required`) on gated
    HF auth errors unless `GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW=1` is set.
    """
    local_dir = data_dir()
    if local_dir:
        root = Path(local_dir)
        for candidate in (root / "problems.jsonl", root / "dataset.jsonl", root / "problems.json"):
            if candidate.is_file():
                if candidate.suffix == ".jsonl":
                    rows = [json.loads(ln) for ln in candidate.read_text(encoding="utf-8").splitlines() if ln.strip()]
                else:
                    rows = json.loads(candidate.read_text(encoding="utf-8"))
                is_prev = len(rows) < FULL_TASK_COUNT
                if is_prev and not allow_preview():
                    raise infra_required(
                        "biomysterybench",
                        f"{DATA_DIR_ENV}={local_dir!r} holds {len(rows)} problem(s), fewer than "
                        f"full {FULL_TASK_COUNT}; set {ALLOW_PREVIEW_ENV}=1 for a preview run.",
                        DOCS_URL,
                    )
                return rows, is_prev, local_dir
        raise infra_required(
            "biomysterybench",
            f"{DATA_DIR_ENV}={local_dir!r} does not contain problems.jsonl/dataset.jsonl/problems.json.",
            DOCS_URL,
        )

    from datasets import load_dataset
    use_preview = allow_preview()
    repo = PREVIEW_DATASET if use_preview else FULL_DATASET
    rev = PREVIEW_DATASET_REF if use_preview else FULL_DATASET_REF
    try:
        ds = load_dataset(repo, split="test", revision=rev)
    except Exception as e:
        raise infra_required(
            "biomysterybench",
            f"Could not load {repo}@{rev} ({type(e).__name__}: {e}). "
            f"Authenticate with HF_TOKEN for the gated full dataset or set {ALLOW_PREVIEW_ENV}=1 "
            f"for the 5-problem ungated preview.",
            DOCS_URL,
        ) from e
    return [dict(row) for row in ds], use_preview, None


def _extract_problem_archive(problem: Dict[str, Any], workdir: Path, base_dir: Optional[str]) -> None:
    """Extract `data/<id>.zip` (if present) into `workdir` safely (rejecting path traversal)."""
    pid = str(problem.get("id") or problem.get("problem_id") or "")
    candidates: List[Path] = []
    if base_dir and pid:
        candidates.append(Path(base_dir) / "data" / f"{pid}.zip")
        candidates.append(Path(base_dir) / f"{pid}.zip")
    zip_path = next((p for p in candidates if p.is_file()), None)
    if not zip_path:
        return
    resolved_root = workdir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (resolved_root / member.filename).resolve()
            if not str(dest).startswith(str(resolved_root) + os.sep) and dest != resolved_root:
                continue
            zf.extract(member, resolved_root)


def _exec_in_sandbox(workdir: str, command: str, timeout_s: int) -> str:
    """Run one bash command inside an ephemeral `--network none` bioinformatics container."""
    cname = f"gbench-bio-{uuid.uuid4().hex[:10]}"
    cmd = [
        "docker", "run", "--rm", "--init",
        "--name", cname,
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
    ]
    if hasattr(os, "getuid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += [
        "-v", f"{workdir}:/workspace",
        "-w", "/workspace",
        image(),
        "bash", "-lc", command,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=credential_free_env(),
        )
        out = (proc.stdout or "")[-12000:]
        err = (proc.stderr or "")[-4000:]
        return f"EXIT_CODE={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", cname],
            capture_output=True,
            timeout=10,
            env=credential_free_env(),
        )
        return f"ERROR: command timed out after {timeout_s}s"
    except Exception as e:
        return f"ERROR: sandbox execution failed: {e}"


def run_biomysterybench(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    limit: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    attempt_count: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run Anthropic BioMysteryBench via Docker bioinformatics sandbox + Gemini rubric judge."""
    ok, reason = check_biomysterybench_prerequisites()
    if not ok:
        raise infra_required("biomysterybench", reason, DOCS_URL)

    problems, is_preview, base_dir = load_problems()
    full_count = len(problems)
    problems, shard_info = apply_shard(problems, eval_name="biomysterybench")
    if limit is not None and limit > 0 and limit < len(problems):
        problems = stratified_sample(
            problems,
            limit,
            key_fn=lambda s: "human_solvable" if s.get("human_solvable") else "all",
            seed="biomysterybench",
        )

    max_rounds = int(os.environ.get(MAX_ROUNDS_ENV) or DEFAULT_MAX_ROUNDS)
    cmd_timeout_s = int(os.environ.get(CMD_TIMEOUT_ENV) or DEFAULT_CMD_TIMEOUT_S)

    temp_root = Path(tempfile.mkdtemp(prefix="gbench-biomysterybench-"))
    workdirs: Dict[int, Path] = {}
    samples: List[Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]] = []
    for idx, prob in enumerate(problems):
        wdir = temp_root / f"p_{idx:03d}"
        wdir.mkdir(parents=True, exist_ok=True)
        _extract_problem_archive(prob, wdir, base_dir)
        workdirs[idx] = wdir
        q = str(prob.get("question") or "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        meta = {
            "id": str(prob.get("id") or prob.get("problem_id") or f"p_{idx:03d}"),
            "category": "human_solvable" if prob.get("human_solvable") else "all",
            "tools": BIOMYSTERYBENCH_TOOLS,
        }
        samples.append((messages, prob, meta))

    async def execute_tool(name: str, args: Dict[str, Any], idx: int) -> str:
        if name != "run_bash":
            return f"ERROR: unknown tool {name!r}"
        command = str(args.get("command") or "").strip()
        if not command:
            return "ERROR: empty command"
        wdir = workdirs.get(idx)
        if wdir is None:
            return f"ERROR: unknown sample workdir {idx}"
        return await asyncio.to_thread(_exec_in_sandbox, str(wdir), command, cmd_timeout_s)

    async def score_traces(sample_traces: List[Dict[str, Any]]) -> None:
        sem = asyncio.Semaphore(8)

        async def _one(trace: Dict[str, Any]) -> None:
            reply_text = trace.get("response_text")
            if reply_text is None:
                return
            sample = trace.get("gold_answer")
            sample_d = sample if isinstance(sample, dict) else {}
            prompt = JUDGE_PROMPT_TEMPLATE.format(
                question=sample_d.get("question", ""),
                answer_rubric=sample_d.get("answer_rubric", ""),
                model_answer=reply_text or "",
            )
            async with sem:
                text, judge_model = await judge_generate_cascade(prompt)
            if text is None:
                trace["judge_grade"] = "JUDGE_OUTAGE"
                trace["judge_model"] = judge_model
                trace["status"] = "OK"
                return
            passed, anti_cheat, why = parse_judge_verdict(text)
            trace["is_correct"] = passed
            trace["judge_model"] = judge_model
            trace["judge_grade"] = "PASS" if passed else "FAIL"
            trace["anti_cheat_pass"] = anti_cheat
            trace["judge_reason"] = why
            trace["status"] = "OK"

        await asyncio.gather(*[_one(t) for t in sample_traces])

    protocol = ToolLoopProtocol(
        reference=f"{FULL_DATASET}@{FULL_DATASET_REF} (run_bash in --network none sandbox)",
        max_rounds=max_rounds,
        house_turn_ceiling=False,
        forced_final=True,
        rendered_calls_in_history=False,
        invalid_arguments_as_error=True,
    )

    try:
        result = run_eval_suite(
            eval_name="biomysterybench",
            model_name=model_name,
            base_url=base_url,
            concurrency=concurrency,
            samples=presharded_for_base(samples),
            async_eval_fn=score_traces,
            thinking=enable_thinking,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            attempt_count=attempt_count,
            tool_executor=execute_tool,
            tool_loop=protocol,
            official_sampling=BIOMYSTERYBENCH_SAMPLING,
            full_set_items=full_count,
        )
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    result["dataset"] = (f"{PREVIEW_DATASET}@{PREVIEW_DATASET_REF}" if is_preview
                         else f"{FULL_DATASET}@{FULL_DATASET_REF}")
    result["preview_mode"] = is_preview
    result["sandbox_image"] = image()
    if is_preview:
        result["leaderboard_comparable"] = False
        prev_reason = result.get("leaderboard_comparable_reason") or ""
        note = f"{ALLOW_PREVIEW_ENV}=1 preview run ({len(problems)} of {FULL_TASK_COUNT} problems)"
        result["leaderboard_comparable_reason"] = f"{prev_reason}; {note}" if prev_reason else note
    return result
