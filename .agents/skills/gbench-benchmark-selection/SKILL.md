---
name: gbench-benchmark-selection
description: Choose or compare gBench benchmark suites for a model, endpoint or evaluation goal. Use when someone asks which benchmarks or evals to run with gBench, whether a suite fits their hardware, network or tool-calling limits, what a suite really measures, or how to plan a cheap screening run, even if they only describe the task (coding, writing, images, agents). Not for running benchmarks, debugging a run, reading results or adding a suite.
---

# Select gBench benchmarks

Planning is read-only: read files in the local checkout (paths are relative to
its root). Unless the user asks, do not run or import gBench, including its smoke
and preflight modes, install packages, load plugins (loading executes them) or
contact endpoints. Never read credential values; name the variable a suite needs
instead. If a source is missing, say what could not be verified.

## 1. Frame the decision

Identify the behavior to measure and the model or endpoint. Separate hard
constraints from preferences and unknowns. Ask only when the answer would change
the choice; otherwise give a conditional plan.

Use `README.md` to pick the mode. Serving performance and stress tests, Golden
Set (`--golden-only`), agent stack (`--quality-only`) and academic or domain
suites (`--evals-only --evals <ids>`) answer different questions. Outside the
suites, follow the linked mode guide, then apply steps 3 and 4.

## 2. Shortlist by what is scored

Search `docs/eval-suites.md`, then read the guide in `docs/evals/` for each
candidate. Confirm the exact ID in `SUITES`
(`gbench/runners/eval_suites/__init__.py`): roadmap entries are not runnable,
and groups expand in `gbench/runners/evals.py`. Say where a score is only a
proxy for the goal, and name any goal no suite covers instead of stretching one.

## 3. Check feasibility

Check each candidate against the constraints that apply: modality, context and
output budget, tool-call parser, dataset access, judge, sandbox, hardware. For a
local-only run, count setup and scoring traffic as well as inference. Exclude
conflicts. List unknown prerequisites and mark the choice conditional on them.

**Stop reading when the guides settle the choice and its prerequisites.** Read
the runner only when a hard constraint, a workload figure or a contradiction
decides the answer. Then follow it into the shared helper it calls: what is
sent, how the reply is parsed, what is executed, what is scored. Catalog labels
and registry tags do not prove behavior, such as native tool calls.

`--eval-limit` is a budget per suite, and suites spend it differently (splits,
modes, episodes, repeats). Check the runner's sampling and any
`eval_limit_plan` before quoting a workload. Subsets are for screening: say what
they omit, and do not compare them with published scores. Do not derive time or
cost from sample counts.

When comparing models, keep the settings that affect the score matched (samples,
sampling, thinking, token and context limits, judge) and flag any deviation.
Scores are comparable only under the same protocol.

## 4. Answer in proportion

Give the smallest set that covers the goal, with the reason, the metric, the
prerequisites and the gaps that remain. Add a suite only for a distinct signal.
If nothing fits, say so. Cite the source for claims that decide the choice, and
keep source facts apart from assumptions.

Include commands only when the user is planning a run. Use exact IDs, mark
unknown values as placeholders, check every flag in `gbench/cli.py` and the
guide, and say that the commands have not been run:

- gBench launches the model: `--models <model> --num-gpus <count>`, plus any
  parser flags the model needs.
- The server already runs, even on localhost: `--models <model>
  --remote-endpoint <url>/v1 --tokenizer <repo-or-path>`. Add `--served-model-id`
  with the exact ID from `/v1/models` when the names differ or the match is
  ambiguous (`match_served_model` in `gbench/core/config.py`). The same name under
  another organization does not match. Without `--models`, the server must list
  one model or the flag must name one. The flag applies to every model in the
  command, so use one model per command. State what the server itself must
  enable, such as a tool-call parser.
