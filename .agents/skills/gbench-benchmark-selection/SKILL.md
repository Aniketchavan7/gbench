---
name: gbench-benchmark-selection
description: Choose or compare gBench benchmark suites for a model, endpoint or evaluation goal. Use when someone asks which benchmarks or evals to run with gBench, whether a suite fits their hardware, network, license or tool-calling limits, what a suite really measures, or how to plan a cheap screening run, even if they only describe the task (coding, writing, images, agents). Not for running benchmarks, debugging a run, reading results or adding a suite.
---

# Select gBench benchmarks

Paths are relative to the checkout root. The source in this checkout is
authoritative: when this page and the code disagree, follow the code and say so.

## What you may run

Reading files is always allowed. Never install packages, contact an endpoint,
start a server or run a suite to choose one. Never read credential values: name
the variable a suite needs.

These commands print and exit. They import the checkout's own gBench package, but
load no plugin, contact no endpoint and start nothing, so you may run them when
`gbench` is installed from this checkout:

- `gbench --help`: every flag.
- `gbench --list evals`: every suite with its pillar, `[tools]` when it sends
  native tools, and whether it runs only when named.
- `gbench --list pillars` and `gbench --list golden`.
- `gbench --eval-provenance`: when each suite was last reconciled upstream.

`gbench --list all` and `gbench --list plugins` import and execute every plugin
file found through `--eval-plugins-dir`, `GBENCH_EVAL_PLUGINS_PATH`, or a
`plugins/` or `gbench/plugins/` directory under the working directory
(`_handle_list` in `gbench/cli.py`). Run them only when none of these is set or
present, or the user says the plugins are trusted. Otherwise read the plugin
files statically. If `gbench` is not installed, or may not match this checkout,
read the sources instead and say so.

`gbench --list-plugins [PATH]` is not a read-only listing either. It imports, and
so executes, the Python files under PATH, recursively, and under every
`GBENCH_EVAL_PLUGINS_PATH` entry. It skips only files whose name starts with
"_", "." or "test_", files named "dataset_utils.py", and files under a directory
whose name starts with "." or "__". PATH defaults to the current directory
(`discover_and_register_plugins` in `gbench/runners/eval_suites/loader.py`), so
run from a checkout it executes the repository's own scripts. Never run it to
choose a suite: read the plugin files statically instead.

`--dry-run` validates a full command as the real run would. It also loads
configured plugins and checks local GPUs for a local run; it does not contact a
`--remote-endpoint`. Run it only when the user explicitly asks.

## 1. Classify the intent

Name the decision the result will inform, then pick the mode in `README.md`:

- Serving speed or load: performance and stress pillars, not eval suites.
- Whether the model and its `/v1` stack behave: Golden Set (`--golden-only`,
  `docs/golden-set.md`). It is a deterministic deployment check, not a capability
  ranking. Suggest it only when that is the question, or as a gate before an
  expensive run whose stack is untested.
- Agent stack quality: `--quality-only` (`docs/quality.md`).
- A capability: eval suites (`--evals-only --evals <ids>`).

Separate screening (does it regress, roughly where does it stand) from a
comparable result (a number to put next to another one). Ask only when the
answer changes the choice; otherwise give a conditional plan.

## 2. Route through pillars and groups

The task words map onto the nine pillars in `BUILTIN_PILLARS`
(`gbench/runners/evals.py`): knowledge and reasoning, math, coding, long
context, tool use and agents, vision, safety, pretraining and base models,
audio. `--evals` also takes the groups `all`, `safety`, `pt`, `audio` and
`plugins` (`EVAL_META_TARGETS`). A group is a starting list, not an answer:
`all` excludes `NAMED_ONLY_SUITES`, and `safety` excludes `cybergym`.

Shortlist by what is scored, not by name: read the row in
`docs/eval-suites.md` and the guide in `docs/evals/<id>.md`, and confirm the ID
in `SUITES` (`gbench/runners/eval_suites/__init__.py`). Roadmap entries are not
runnable. Say where a score is only a proxy, and name any goal no suite covers.

## 3. Filter by feasibility

Check each candidate against the user's environment. Mark each item verified (a
source says so) or assumed (the user has not said):

- Endpoint: pretraining suites call raw `/v1/completions`, not chat, and the
  log-likelihood ones (`mmlu`, `wmdp` and others) also need logprobs. On vLLM,
  `mmlu` needs `--max-logprobs 100`; gBench sets it on servers it launches, a
  remote server must set it. The context window must hold the prompt plus the
  suite's output budget.
- Modality: vision and audio suites need an endpoint that accepts those inputs.
- Tool calls: suites tagged `[tools]` (`TOOL_CALLING_SUITES`) need the server's
  tool-call parser enabled; a local run without `--tool-call-parser` is refused.
- Judge: judged suites need `GEMINI_API_KEY` or `GEMINI_API_KEYS`.
  `GEMINI_SUITES` (`gbench/smoke.py`) lists many but not all of them (`xstest`
  and `harmbench` judge too), so check the suite's row and guide. Other backend
  keys are in `docs/evals/env-knobs.md`.
- Code execution: suites that run model code on the host (`codeforces`,
  `cruxeval`, `lcb`, `scicode`) need bubblewrap, which is Linux only
  (`GBENCH_SANDBOX`, `docs/evals/toolchains.md`).
- Docker: containerized suites need Docker and the images gBench builds
  (`docs/evals/toolchains.md`). Some images are `linux/amd64` only, which matters
  on Apple Silicon. Suites that create a network per task can exhaust Docker's
  address pool (`docs/evals/docker-sandboxes.md`).
- License and access: `--exclude-nc`, `--exclude-gated` and
  `--exclude-undeclared` drop suites by dataset license or gated access
  (`gbench/runners/eval_suites/licenses.py`). Ask about commercial use and
  gated Hugging Face access when the plan depends on them.

Drop a suite that conflicts with a hard constraint and say why. A missing
prerequisite is an environment limit, not a weakness of the model. Read a runner
only when a guide leaves a deciding fact open; labels and tags do not prove
behavior.

## 4. Choose the smallest set

Give the fewest suites that cover the goal. Add one only for a distinct signal;
two suites on the same skill and protocol are redundant unless the user wants
both. If nothing fits, say so.

`--eval-limit` is a per-suite budget that suites spend differently; check the
guide or runner before quoting a workload, and do not derive time or cost from
sample counts. A subset is screening only.

## 5. Check comparability

Matching suite names never make scores comparable. Two results are a
like-for-like model comparison only when `scaffold_id` is held and `subject_id`
moves (`docs/scaffold-versioning.md`). Each eval result records
`leaderboard_comparable` and every reason it is not in
`leaderboard_comparable_reason` (`docs/results.md`): subsets, partial shards,
substituted services, self-judged runs, sampling deviations. Before a run you can
only predict these; say which apply. Keep samples, sampling, thinking, token and
context limits and judge matched between models.

A suite reported `INFRA REQUIRED`, `ERROR` or `TIMEOUT`, a judge outage or a
withheld score is a harness failure (exit code 2), not a score of 0 and not
evidence about the model.

## 6. Answer in this format

1. **Goal**: one line, and whether the plan is screening or comparable.
2. **Suites**: a table with suite, what it measures, headline metric,
   prerequisites, and verified vs assumed.
3. **Gaps**: what no listed suite covers, and suites dropped with the reason.
4. **Comparability**: what will or will not be comparable, in gBench's terms.
5. **Commands**, only when the user plans a run: exact IDs, placeholders for
   unknown values, every flag checked in `create_parser()` (`gbench/cli.py`).
   Say whether they were checked with `--dry-run` or not run at all.

Command shapes:

- gBench launches the model: `--models <model> --num-gpus <count>`, plus the
  parser flags the model needs.
- The server already runs, even on localhost: `--models <model>
  --remote-endpoint <url>/v1 --tokenizer <repo-or-path>`. Add
  `--served-model-id` with the exact ID from `/v1/models` when the names differ
  (`match_served_model` in `gbench/core/config.py`); it applies to every model in
  the command, so use one model per command.

## Examples

**Coding, endpoint already served on this Linux host, no Docker, no judge key.**
`lcb` (LiveCodeBench; headline `accuracy`, upstream's pass@1 over 10 samples
per problem) runs model code in bubblewrap and needs no Docker, judge or tools.
Repository-level suites such as `swe_bench_pro` are dropped: they need Docker.
Gap: agentic coding. Screening with `--eval-limit` is not comparable to the
LiveCodeBench leaderboard.
`gbench --models <model> --remote-endpoint http://localhost:<port>/v1 --tokenizer <repo> --evals-only --evals lcb --eval-limit <n>`

**Vision reasoning, commercial user.** `mmmu_pro` (multimodal multiple choice,
Apache-2.0) needs an endpoint that accepts images. Add a document or chart suite
only if reading documents is part of the goal, and check its license with
`--exclude-nc` in mind.

**Safety for a base model.** Most safety suites send chat prompts, and several
score refusals with the Gemini judge; a base model is not built for either.
`wmdp` is scored from `/v1/completions` logprobs and fits a base model, but it
measures hazardous knowledge, a proxy, not refusal behavior. Say that refusal
safety is a gap until the model is instruction tuned.
