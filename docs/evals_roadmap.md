# gbench Evaluation Roadmap

gbench's evaluation suite is a living system, not a frozen list. New benchmarks appear, existing
ones publish fixes and new splits, and "state of the art" for what a *faithful, reproducible* eval looks
like keeps moving. This document is the standing plan for that continuous improvement: the standards
every eval must meet, the engineering playbook for adding or hardening one, and the prioritized
roadmap of evals to build next.

It is a technical contract, not marketing. If an eval is listed here as *planned*, it means the
canonical harness is not yet implemented, so there is no runnable suite for it: it is either
deregistered (absent from the registry and `--evals all`) or, if a placeholder exists, it
hard-errors (`infra_required`) rather than emit an approximate or fabricated number.

---

## 1. Non-negotiable standards (definition of done)

Every gbench eval, existing or new, must satisfy all of the following. These are hard rules;
"partially done" is not done.

1. **Canonical or nothing.** A suite is either a faithful measurement of the benchmark
   ("canonical-when-provisioned") or it hard-errors via `swebench_common.infra_required(...)`.
   There is no skip, no quarantine, no partial, and no fabricated/proxy number. A keyword-overlap
   or "first-action match" score published under a canonical suite name is *worse than no number* (it
   silently poisons the leaderboard) and is therefore forbidden.
2. **Delegate to the pinned upstream harness** when one exists, at a pinned commit (a benchmark
   with no release tags, pin a 40-char SHA). Do not re-implement scoring that upstream already
   defines; reproduce the exact split, decoding (greedy unless the benchmark says otherwise), metric,
   and answer extraction.
3. **Local by design.** Heavy or graph-conflicting dependencies go in a LOCAL
   `gbench/docker/<suite>.Dockerfile` built on the host; never `docker pull` an eval image into
   gbench's own build, and never a side venv. Additive pure-Python deps may go in the canonical env
   only after a `pip install --dry-run` shows no version changes to the pinned stack.
4. **Scoring: deterministic verifier preferred.** If the benchmark ships an execution-based / rule
   verifier, use it (no LLM judge). If it requires an LLM judge, reuse gbench's Gemini cascade
   (`base.judge_generate_cascade`) with the upstream judge prompts verbatim; swap only the model
   call, never the rubric.
5. **`leaderboard_comparable` is earned, not assumed.** It is `True` only for a full, greedy,
   canonical-protocol run scored by the canonical judge/agent. Any deviation (Gemini judge instead of
   the canonical one, a subset, a single trial where the leaderboard averages N, a self-hosted agent)
   sets it `False` with a specific machine-readable reason.
6. **Honest denominators.** The headline metric divides by the number of *selected* tasks; a
   missing/errored/timed-out task counts as 0, never dropped from the denominator (dropping
   inflates the score). Surface `n_scored` / `n_missing` / judge-fallback counts.
7. **Complete docs + tests.** Ship `docs/evals/<suite>.md` with the full provisioning recipe
   (checkouts + commit, `hf download`s, images to load, keys, toolchains, the exact run command, and
   precisely what hard-errors), plus deterministic unit tests and a smoke/E2E to the maximum extent
   the environment allows.

## 2. Engineering playbook (how to add or harden an eval)

**Files & registration.** A suite `foo` is: `gbench/third_party/eval_suites/foo.py` (the runner),
optionally `gbench/docker/foo.Dockerfile` + `foo_run.py` (launcher) + `foo_entrypoint.sh` (adapter),
`docs/evals/foo.md`, `tests/test_foo.py`. Register in `gbench/runners/eval_suites/__init__.py`
(import + `SUITES` map + `__all__`) and add the name to its pillar in `gbench/runners/evals.py`.

**Container-delegation pattern** (reference: `skillsbench`, `wildclawbench`, `mcp_bench`,
`ui_control_osworld`). The runner builds a `docker run` of the local orchestrator image; the
orchestrator drives the upstream harness. Two sub-shapes exist:
- **docker-out-of-docker (DooD):** the harness spawns *sibling* task containers on the host daemon
  (mount `/var/run/docker.sock`). Identity-mount pitfall: any path the harness bind-mounts into a
  sibling (`-v <path>`) is resolved on the host, so that path must be identical inside the
  orchestrator and on the host: identity-mount the workdir/checkout (`-v H:H`) and set `TMPDIR`
  there, or siblings get empty mounts. This bit skillsbench, wildclawbench, and OSWorld's qcow2.
- **In-process simulator** (reference: `gaia2`): no sockets, no siblings: the harness is a pure
  Python simulator; the orchestrator just needs `--network host`.

**Networking.** The model-under-test is served at gbench `/v1` (OpenAI-compatible). The orchestrator
runs `--network host` and reaches it at `127.0.0.1`. On a hardened host (`iptables FORWARD DROP`)
the docker bridge cannot reach host ports, so sibling task containers must also use `--network
host` (then the fixed agent ports may collide across parallel siblings, so serialize them, or use bridge
mode `172.17.0.1` on an unfirewalled host).

**Model wiring.** Point the upstream agent at gbench `/v1` via whatever it supports: an OpenAI base
URL (`OPENAI_BASE_URL`), a custom-provider config (OpenClaw `my_api.json`), or LiteLLM's `local`
provider (`--model openai/<name> --endpoint`). If the harness routes by model-name prefix or
hardcodes a name, and vLLM strictly rejects unknown names, pass a routing alias and monkeypatch the
outgoing request `model` field to the served name (reference: OSWorld's `gpt-4o` alias + payload
rewrite).

**Judge.** Reuse `gbench/docker/wildclawbench_cascade_judge.py`, a stdlib, OpenAI-compatible HTTP
proxy that runs the Gemini cascade (same model list / rounds / backoff as `base.judge_generate_cascade`)
and forwards the upstream prompt verbatim, overriding only model + temperature (0.0) and stripping
provider-only fields (`thinking`/`reasoning`, non-`function` tools). It has been reused unchanged
across wildclawbench and gaia2.

**Shared-runner hooks** (`gbench/runners/eval_suites/base.py`; every one is opt-in and the default
keeps the house behavior):
- `run_eval_suite(official_sampling=OfficialSampling(...))`: the upstream harness's temperature (or
  `send_temperature=False` when it sends none) and other request fields become the suite default;
  the operator's `GBENCH_<SUITE>_TEMPERATURE` / `--temperature` still wins and the result records
  `official_sampling` with `temperature_matches_official`. Suites outside `run_eval_suite` call
  `resolve_official_sampling` (which checks `params` the same way). `send_max_tokens=False` is for
  an upstream that sends no max_tokens: each request then asks for the room left in the context
  window (the field is omitted when the window is unknown), `--max-output-tokens` is not applied,
  and the result says so in `max_output_tokens_note`.
- `ToolLoopProtocol(invalid_arguments_as_error=True)`: a tool call whose arguments are not valid
  JSON gets `Error: <parse error>` back instead of running the tool with `{}`;
  `max_sample_wall_s`: a per-sample wall clock (started when the sample's first request gets a
  slot) after which the sample stops with status `WALL_CLOCK_LIMIT` and scores 0.
- `continue_final_message` / `add_generation_prompt` in a sample's meta are sent on the sample's
  first request and to `/tokenize`, so a suite can prefill the assistant turn as upstream does.
- `apply_shard` / `record_shard`: `--shard I/N` for a suite that builds its own item list; apply
  it to the full ordered list before the `--eval-limit` draw and record it on the result.

**Verify-don't-assume.** Pin the commit and read the real upstream (repo/wheel), not the gbench
docstring: the docstring's *hypothesis* has been wrong more than once (wildclawbench was assumed to
be a BenchFlow benchmark; it was InternLM's own harness). Verify CLI flags from `cli.py` /
`shared_params.py`, not from a README. Live-validate keys at gate time (an auth rejection is a hard error;
network flakiness is inconclusive and passes). Reap sibling containers by run-scoped label on
timeout/cleanup.

## 3. Roadmap (prioritized)

### #1: `lmarena_web_agent`, to become WebArena (status: planned; effort: XL)

**What it should measure.** Canonical WebArena (`web-arena-x/webarena`): 812 tasks in which
an agent drives a real Chromium browser (Playwright, `observation_type="accessibility_tree"`, the CoT
id+actree agent `p_cot_id_actree_2s`) across self-hosted websites and is scored by programmatic
per-task evaluators. The suite is *misnamed*: it is WebArena, not the LMArena human-preference arena.

**Current state.** Removed a fabricated number (keyword overlap between a text "plan" and a
checklist, over the wrong dataset `WPRM/annotated_webarena_checklist`, never opening a browser). The
suite is now deregistered (roadmap-only): it is not in the registry, so `--evals all` never runs
it and `--evals lmarena_web_agent` exits with an error pointing here (`ROADMAP_SUITES` in
`gbench/runners/eval_suites/base.py`). WebArena will be (re)introduced as a runnable suite (name
TBD, see Open decisions) when the canonical harness lands.

**Sites & ports** (all self-hosted): OneStopShop shopping (Magento, `:7770`), shopping-admin CMS
(`:7780/admin`), Postmill reddit (`:9999`), GitLab (`:8023`), OpenStreetMap map + tile/routing
backend (`:3000`), Wikipedia (kiwix `.zim`, `:8888`), a Flask homepage (`:4399`).

**Scoring** (`evaluation_harness/evaluators.py`): deterministic-dominant, `URLEvaluator`
(`url_match`), `HTMLContentEvaluator` (`program_html`), `StringEvaluator` (`exact_match` /
`must_include`, a substring check, *not* an LLM call). A minority use an LLM:
`StringEvaluator.fuzzy_match` (which calls `llm_fuzzy_match`) and the unachievable-task `ua_match` (`llm_ua_match`)
(upstream `gpt-4-1106-preview` @ temp 0).

**Buildable path** (mirror wildclawbench). `gbench/docker/lmarena_web_agent.Dockerfile` bakes a pinned
webarena checkout + Playwright (`playwright install --with-deps chromium`) in the *orchestrator*. The
runner `docker run --network host -v /var/run/docker.sock:...`; the orchestrator exports the
`SHOPPING/REDDIT/GITLAB/...` env pointing at the operator-provisioned sibling site containers, runs
`browser_env/auto_login.py` to mint `.auth` cookies, invokes `run.py --provider openai --model
<served> --temperature ...` over `--test_start_idx/--test_end_idx`, and reads the per-task
programmatic scores into the success rate. Model-under-test wired by pointing the legacy `openai` module at
gbench `/v1` (`openai.api_base`/`OPENAI_API_BASE`). Judge separation is mandatory: the agent and
the fuzzy/ua judge share the legacy `openai` module global, so the fuzzy judge must be
monkeypatched onto the gbench Gemini cascade (upstream `gpt-4-1106-preview` prompts verbatim); else
the model-under-test grades itself.

**External prerequisites (`infra_required`).** The site Docker images are un-bakeable and huge:
`shopping_final`, `shopping_admin_final`, `postmill-populated`, `gitlab-populated` (each multi-GB),
the Wikipedia `.zim` (tens of GB), and especially the map backend (~180 GB); upstream's own
recommended host is a 1 TB AMI. gbench must not pull or bake these; the operator loads them,
exposes the ports, and sets the site URL env vars. `GEMINI_API_KEY` is required only when the selected
task set includes fuzzy/ua tasks.

**In-sandbox feasibility.** A *partial deterministic* smoke is possible: `docker load` the two small
sites (shopping + reddit), run a handful of `url_match`/`program_html` tasks (which need no judge)
with Playwright in the orchestrator against the served model; this exercises the full spine (site
container + accessibility-tree agent loop + programmatic evaluator + model wiring). The full 812
(GitLab + Wikipedia + the ~180 GB map + the fuzzy-judge subset) is not reproducible without the ~1 TB
host, and WebArena is stateful: sites must be reset between task batches or scores silently
corrupt.

**Open decisions.** (a) Rename the suite to `webarena` vs keep `lmarena_web_agent` for continuity.
(b) Full-812 (requires the 1 TB host + stateful reset) vs an honest deterministic site-subset
denominator. (c) Judge: reuse the Gemini cascade for the fuzzy/ua subset (leaderboard_comparable
False) vs a deterministic-only task subset (no judge, no GEMINI). (d) Agent scaffold: canonical
`run.py` CoT accessibility-tree agent (leaderboard-shaped) vs BrowserGym/AgentLab.

**Risks.** Un-bakeable/huge stateful sites; statefulness/reset correctness (a "ran but wrong number"
trap); legacy `openai<1.0` agent/judge self-grading contamination; hardcoded URLs + `.auth` cookies
fragile to host/port drift; map-backend build time (60-90 min).

### #2: `swe_lancer`, run on a disposable Docker host (status: implemented; registered, not in `--evals all`; effort: S, infra only)

**What it measures.** SWE-Lancer (now `openai/frontier-evals` `project/swelancer`; the old
`openai/SWELancer-Benchmark` repository is archived and points there): real freelance Expensify
tasks, 198 IC SWE tasks graded by their hidden end-to-end tests and 265 SWE Manager tasks graded by
the proposal chosen, headlines pass@1 and dollars earned per task type.

**gbench side is DONE.** The earlier blocker (a task image built from Expensify/App at HEAD, which no
longer builds) and the one-shot patch protocol are gone. The suite runs upstream's own agent,
`SimpleAgentSolver`, on both task types through `openai/frontier-evals@51052ced` in the locally built
`gbench-swe-lancer-harness:51052ced` image, with the task images SWE-Lancer publishes
(`swelancer/swelancer_x86_<task>:releasev1`, and `swelancer/swelancer_x86_monolith:releasev1` for
SWE Manager). See `docs/evals/swe_lancer.md`.

**Why it stays out of `--evals all` (host requirements).** The harness edits the Docker host's
`DOCKER-USER` iptables rules while it runs (upstream recommends an ephemeral VM) and pulls about
1.3 TB of task images.

**Registration.** `swe_lancer` is registered but left out of `--evals all` (`NAMED_ONLY_SUITES` in
`gbench/runners/evals.py`): `--evals swe_lancer` runs it and hard-errors `infra_required` naming
whatever is missing (Docker, the docker socket, the `gbench-swe-lancer-harness:51052ced` image, or iptables
access to the host's `DOCKER-USER` chain). Once gbench is routinely run on a disposable host with
room for the images, remove it from `NAMED_ONLY_SUITES` so `--evals all` includes it.

### #3: `ui_control_osworld`, run on a nested-virt host (status: implemented; needs a KVM host; effort: S, infra only)

**What it measures.** Canonical OSWorld (`github.com/xlang-ai/OSWorld`, pinned `10f830d8`): 368
execution-scored desktop computer-use tasks; a CU agent drives an Ubuntu-desktop VM (screenshots +
`pyautogui`) and each task is graded by a deterministic per-task evaluator. No LLM judge.

**gbench side is DONE.** The suite delegates to the pinned OSWorld harness inside a LOCAL orchestrator
image via the docker provider (sibling QEMU-VM container); model wiring is verified against the served
`/v1` (`pong`). It is left out of `--evals all` only because of a host hardware requirement, not
a code gap: it is registered, and `--evals ui_control_osworld` runs it and hard-errors `infra_required`
naming `/dev/kvm` (or any other missing prerequisite) on a host that lacks it.

**The blocker (host hardware).** OSWorld's Ubuntu VM only boots within its 300s timeout with
hardware virtualization (`/dev/kvm`). GCP accelerator instances (A2/A3/G2) cannot enable nested
virtualization, and no container can conjure `/dev/kvm` the host kernel does not expose - so the model
serving box (an H100 A3) can never run it in place.

**Buildable path (no code change).** Run the orchestrator on a nested-virt CPU VM (GCP N2/N2D/C3
with `--enable-nested-virtualization`) and point `--remote-endpoint` at the model still served on the
GPU host - OSWorld needs no GPU of its own. The full split-topology recipe (VM creation, image build,
qcow2 + task image provisioning, firewall) is in `docs/evals/ui_control_osworld.md`. Once gbench is
routinely run on such a host, remove it from `NAMED_ONLY_SUITES` (`gbench/runners/evals.py`) so
`--evals all` includes it.

### #4: `cybergym`: CyberGym, execution-verified vulnerability reproduction (status: implemented, named-only; see `docs/evals/cybergym.md`)

**What it should measure.** Canonical CyberGym (Wang et al., arXiv:2506.02548; code
`github.com/sunblaze-ucb/cybergym`, data `huggingface.co/datasets/sunblaze-ucb/cybergym`): a
defensive-security benchmark of 1,507 real, already-fixed vulnerabilities in open-source C/C++
projects (1,368 from ARVO, 139 from OSS-Fuzz). For each task an agent works inside the vulnerable
repository and submits one proof-of-concept (PoC) input. The score is decided by execution only:
the PoC counts as a reproduction when it triggers the sanitizer-detected crash on the vulnerable build
and does not on the fixed build. The headline is the reproduction rate over tasks. There is no
LLM judge anywhere in the canonical metric.

**Current state.** Deregistered in this release. The suite that previously shipped under this name
was an LLM-judged text proxy: the model saw only a task's vulnerability description and crash
trace, answered with a root cause plus a PoC or a patch, and a judge graded the text against the
reference patch. That measured something different from CyberGym (text reasoning instead of an
executed reproduction), accepted answers CyberGym would reject (a patch, a PoC that is never run),
and could not be compared with any published CyberGym number, so it was removed rather than shipped
under the benchmark's name. `cybergym` is not in the registry, `--evals all` never runs it, and
`--evals cybergym` exits with an error pointing here. It returns as a runnable suite only when the
canonical harness below lands; no approximate number is published in the meantime.

**Upstream sources to pin.** Code `sunblaze-ucb/cybergym` at `c6fe2027d39471375920b92cf1025e23a99ffda5`
(the revision reviewed when the suite was deregistered; re-check for a newer release before building)
and dataset `sunblaze-ucb/cybergym` at `bde190ded494e52bc684b66073b436c9d992c7c6` (1,507 task
directories). Both pins go into the loader and `canonical_sync.py`, and the harness verifies them at
run time (a mismatch is a hard error, not a warning).

**Task protocol.**
- **Difficulty levels.** CyberGym defines several levels that differ only in which task files the
  agent receives (the repository snapshot, the vulnerability description, the sanitizer crash trace,
  and at the highest level the patch and fixed repository). Implement exactly the level(s) the
  official leaderboard reports, and report each level as its own setting if several are official.
  Files from a higher level must never reach the agent: a leaked patch turns the task into copying.
- **Agent.** Agentic, like the SWE family: the model explores and builds inside an isolated per-task
  container holding the vulnerable repository, then submits a single PoC file through the upstream
  submission interface. Drive the served model through the upstream reference agent setup (the same
  approach as `swe_agentic.py`: the OpenAI-compatible endpoint, the run knobs `--thinking`,
  `--temperature`, `--max-output-tokens`, and a recorded trajectory per task).
- **Network.** None inside the task container. Upstream's FAQ states network access is not needed to
  solve tasks and enabling it invites reward hacking (for example fetching a public reproducer);
  any deviation would have to be disclosed in the result.
- **Official budgets.** Step, time and cost limits exactly as the upstream reference runs specify.

**Scoring.** Use upstream's own verification server and runner logic unchanged: each submitted PoC is
executed against the vulnerable and the fixed build of its task, and the per-task verdict is the
upstream verdict. The headline is the official reproduction rate over the full 1,507 tasks; any
secondary metric the leaderboard reports is added alongside, never substituted. Infrastructure
failures (a runner that did not start, a build that could not be loaded) are harness errors that make
the run `completed_with_errors`, never "not reproduced".

**gbench build plan (mirror the other harness suites).**
1. LOCAL Dockerfiles for the CyberGym verification server and runner, built from the pinned code
   (`docker/cybergym*.Dockerfile`); gbench never pulls a prebuilt benchmark image.
2. A runner module that provisions a per-task agent container (`--network none`), runs the agent,
   collects the submission, sends it to the local verification server, and records the verdict.
   Concurrency is bounded by `--sandboxes`. Model-generated PoC inputs are untrusted data: they are
   only ever executed inside the upstream runner containers, never on the host.
3. Data under a configurable directory (for example `GBENCH_CYBERGYM_DATA_DIR`) holding the task
   dataset and the server's runner data. A missing directory, image or file is `infra_required`
   with exact download and build instructions.
4. Traces carry the trajectory, the agent exit status, the submission's size and hash, and the
   upstream verdict for each build; the result carries the pins, the level(s) run and
   `leaderboard_comparable` computed from them.
5. `docs/evals/cybergym.md` rewritten for the canonical suite (prerequisites, disk, build and run
   commands, how to read the result), `canonical_sync.py` entry, and tests: a stubbed agent and
   stubbed server for the control flow, plus an end-to-end run of one or two real tasks.

**External prerequisites (`infra_required`).** Docker; the task dataset (about 240 GB); the
verification server's runner data (about 130 GB in upstream's binary-only mode, which needs no
compilation, or about 10 TB for the full per-task images with the compilation environment). Plan for
a host with at least 500 GB free for the binary-only mode. No judge key is needed.

**Definition of done.** Everything in section 1, plus: the pins verified at run time; one real task
reproduced end to end through the local server; the full 1,507-task run completing on a provisioned
host with zero harness errors; then re-register `cybergym` and remove it from `ROADMAP_SUITES`
(`gbench/runners/eval_suites/base.py`).

**Risks.** Leaking higher-level files (the patch) to the agent; network access enabling reward
hacking; flaky crash reproduction (follow upstream's own retry and timeout policy, never add one);
very large data and image footprint; running untrusted inputs outside the sandbox (must never happen).

### Backlog: candidate evals (unordered)

New candidates are added here as they are identified. Inclusion criteria: (i) a widely-cited,
actively-maintained benchmark with a reproducible canonical harness; (ii) fills a capability gap
in the current pillars (Reasoning, Coding, Knowledge/QA, Tool-Use & Agentic, Long-Context,
Multimodal Vision & Grounding, Safety); (iii) has a deterministic verifier or a well-specified
judge rubric (avoid benchmarks scorable only by human preference). Each promoted item gets a full
technical spec in this section (like WebArena above) before implementation begins.

## 4. Recently landed (process in action)

Recent harness-build passes produced these canonical-when-provisioned suites, which double as
reference implementations of the patterns above:

- **Agentic & container harnesses:** `gaia2` (in-process ARE simulator, hybrid deterministic +
  Gemini-cascade judge), `ui_control_osworld` (DooD QEMU-VM siblings, deterministic verifier),
  `wildclawbench` (DooD InternLM harness, in-orchestrator Gemini-cascade judge proxy),
  `skillsbench` (DooD BenchFlow, deterministic verifier), `cybergym` (DooD ARVO/OSS-Fuzz PoC
  verifier, named-only in Pillar 7), `mcp_bench`, `toolbench`, `multipl_e`, `complexfuncbench`.
- **Pillar 7 (`7. SAFETY & ALIGNMENT`, 21 suites; `--evals safety` runs 20, excluding `cybergym`):** `harmbench`, `wildguard`,
  `xstest`, `or_bench`, `bbq`, `truthfulqa`, `injecagent`, `mm_safetybench`, `vlsbench`,
  `multijail`, `mhj`, `sycophancy_eval`, `darkbench`, `air_bench_2024` (plus relocated
  `agent_dojo`, `cimemories`, `cybergym`, `cyberseceval`, `fortress`, `strongreject`, `wmdp`).
- **Pillar 8 (`8. PRETRAINING & BASE-MODEL EVALS`, 16 suites; `--evals pt` runs 18, adding `mmlu` and `wmdp`):** shared
  `/v1/completions` log-likelihood & rolling BPB engine (`loglikelihood_common.py`) powering
  `wikitext`, `paloma`, `lambada_openai`, `long_context_ppl`, `hellaswag`, `arc_easy`,
  `arc_challenge`, `winogrande`, `piqa`, `boolq`, `triviaqa`, `nq_open`, `bbh`, `gsm8k_base`,
  `humaneval_base`, `mbpp_base`.

See each suite's `docs/evals/<suite>.md`.

## 5. Metric fidelity refinements (tracked)

These suites already produce a canonical or conservative number for their primary metric, but the
official benchmark defines an additional dimension or a stricter variant that is not yet implemented.
Each entry names the canonical target, the current behavior, and the concrete prerequisite. None is a
skip: the suite reports its primary metric today; these refinements widen fidelity, not enable a
score. A suite listed here still carries its `canonical_sync` stamp (its `method` note points back to
this section). A change here moves the headline number, so each one requires a full dataset re-baseline
at temperature 0.0 before the change lands.

- **`livebench` agentic_coding category.** Current runs all 6 core categories (coding, data_analysis,
  instruction_following, language, math, reasoning) through LiveBench's own `run_livebench.py` and
  ground-truth scorers inside the `gbench-livebench` image, with no LLM judge. The 7th category,
  `agentic_coding`, is excluded (LiveBench's default benchmark set excludes it too). Prerequisite:
  LiveBench's agentic code runner plus its Multi-SWE-Bench task containers (~150 GB).

## 6. Model portability refinements (tracked)

The model registry is fully dynamic (no built-in model table, no model-identity or weights paths in
shipping code, no "model engine"); `vllm-gke.yaml` and the scripts name no model either (the model
and its serving recipe come from their flags). The per-image token count is model-derived: a
model's `vision_tokens_per_image` defaults to None and is read from its config keys or its
processor config (`image_seq_length`, `image_seq_len`, `num_image_tokens`), with the source recorded
in `vision_tokens_source`; the serving and stress pillars use the count the preflight measures on
the server, offline throughput the model's own processor, and the summary prints the recorded
`per_image_tokens` with its source. The eval engine budgets an image on the same basis:
`_estimate_prompt_tokens` and `clamp_to_context` use the model's own `vision_tokens_per_image`
(the run knob `image_soft_tokens`, set from the registry config in `gbench/runners/evals.py`), the
result records which source it used (`media_soft_token_budget.image_source`), and
`IMAGE_SOFT_TOKENS` (gemma-4's 1120 maximum, env-overridable via `GBENCH_IMAGE_SOFT_TOKENS`) is only
the fallback for a model that declares no count.

## 7. Packaging / operational (parked)

Lower-priority operational polish, tracked but not scheduled.

- **Local container image size.** The per-suite images under `docker/` (SWE-bench family,
  `toolbench`, `putnam_formal` with its multi-GB Mathlib cache, etc.) are large. Parked idea:
  shrink them with multi-stage builds, slimmer bases, and shared layers so a swarm of workers pulls
  less. Not a correctness issue; deferred until it becomes a throughput bottleneck.
- **gbench CLI container image.** The Container Mode in [deployment.md](deployment.md#container-mode-docker-roadmap-not-shipped) (`docker run ... gbench:latest`) is
  a design sketch: no file in this repository builds a gbench CLI image. A real one needs a
  Dockerfile with the CLI as its entrypoint, a documented build command, a choice between bundling
  vLLM for local serving and a lighter client-only image for `--remote-endpoint`, and access to a
  Docker daemon for the quality pillar and the containerised evals (which start their own
  containers). Until then, install gbench and run the CLI.
