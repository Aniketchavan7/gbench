# Agent's Last Exam (`agents_last_exam`)

* **Pillar:** 5. Tool Use & Agentic Workflows (`NAMED_ONLY_SUITES`)
* **Upstream harness:** [`rdi-berkeley/agents-last-exam`](https://github.com/rdi-berkeley/agents-last-exam) (`2e91edd3cd26baa35a38127c90c8e5241dfbe62f`, v1.1)
* **Data repositories:** `agents-last-exam/agents-last-exam-data-archive` (gated, includes hidden `reference/` via `scripts/fetch_task_data.sh`), `agents-last-exam/agents-last-exam-data` (public `input/` + `software/`, omits `reference/`), `agents-last-exam/ale-images-qcow2`
* **Tasks:** 122 active 2-level `<domain>/<task>` tasks in `selected_tasks/full.txt` (119 in `cpu.txt`, 78 Docker-compatible Linux tasks in `selected_tasks/docker_support.txt`, 3 GPU tasks in `selected_tasks/gpu.txt`)
* **Scoring:** Per-task graders executed via `python -m ale_run run <experiment.yaml>` (bundled `terminus_2` agent, `run.json` + `eval_result.json`; deterministic graders for most tasks, plus an optional external LLM judge for tasks detected by upstream `judge_preflight.py`)

## Prerequisites

1. Docker daemon reachable and `/var/run/docker.sock` present.
2. Build the local orchestrator image (uses `uv sync --all-packages --locked --no-dev`, upstream `env/host-deps.json` system packages, and build-time `env/verify_host_env.sh`; carries label `org.gbench.ale_harness=3`):

   ```bash
   docker build -t gbench-agents-last-exam:2e91edd3 \
     -f gbench/docker/agents_last_exam.Dockerfile \
     gbench/docker
   ```

3. Pull the pinned Docker task sandbox image (~37.4 GB compressed; checked upfront by preflight):

   ```bash
   docker pull agentslastexam/ale-ubuntu22-docker:v1.1@sha256:0b223c5042bedfa78f37f17881f6b410aa3d745310b667e5dff62637363c5085
   ```

4. Accept the gate on HuggingFace for `agents-last-exam/agents-last-exam-data-archive` (full `input/` + hidden `reference/` grading) or use the public `agents-last-exam/agents-last-exam-data`, export `HF_TOKEN`, download the task data locally, and export `GBENCH_ALE_DATA_DIR=/path/to/ale-data`:

   ```bash
   export HF_TOKEN=...
   # Full gated archive (includes hidden reference/ for deterministic graders):
   hf download agents-last-exam/agents-last-exam-data-archive \
     --repo-type dataset \
     --local-dir /path/to/ale-archive
   mkdir -p /path/to/ale-data
   tar -xzf /path/to/ale-archive/ale-tasks-data.tar.gz -C /path/to/ale-data
   # Or run upstream's scripts/fetch_task_data.sh from rdi-berkeley/agents-last-exam@2e91edd3
   ```

5. **Graders and credentials:** gbench runs the orchestrator container with a credential-free environment (it never forwards raw external judge API keys into the container). Local Docker runs therefore cover deterministic-grader tasks; tasks requiring an external LLM judge (`judge_preflight.py`) are not evaluated with host judge keys. Deterministic graders require the hidden `reference/` files from the gated `agents-last-exam/agents-last-exam-data-archive` (if absent, gbench flags the task as a `missing_reference_data` harness error rather than scoring `0.0`). Note also that at upstream `2e91edd3`, `Terminus2Deployer` can leave a detached `tmux` server running inside the sandbox after `harbor-terminus2` exits, causing `ale_run.executors._sandbox_entry.supervise()` to wait until the task's `timeout_s` budget expires.

## Running

`agents_last_exam` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`). For local Docker execution, select the 78 Docker-compatible Linux tasks with `GBENCH_ALE_TASK_SET=docker`:

```bash
export GBENCH_ALE_DATA_DIR=/path/to/ale-data
export GBENCH_ALE_TASK_SET=docker
gbench --evals-only --evals agents_last_exam --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --max-output-tokens 65536 --sandboxes 4
```

The orchestrator container runs on `--network host` (non-root `--user`, `--cap-drop ALL`, `--security-opt no-new-privileges`) so it can reach each sibling task container's loopback CUA server (`127.0.0.1:<port>`), while task containers run on Docker's `bridge` network (gated by `require_task_network_blocked`) and reach the model only through gbench's host-side `EndpointRelay` (`OPENAI_API_KEY=EMPTY`). Cua SDK PostHog and OpenTelemetry reporting are disabled in the image, runner command, and in-container driver (`CUA_TELEMETRY=false`, `CUA_TELEMETRY_ENABLED=false`, `CUA_TELEMETRY_DISABLED=1`, `OTEL_SDK_DISABLED=true`, `DO_NOT_TRACK=1`, `POSTHOG_DISABLED=true`, `ANONYMIZED_TELEMETRY=false`, plus `/ale-home/.cua/config.toml`).

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_ALE_DATA_DIR` | *(required)* | Local directory containing provisioned ALE `<domain>/<task>/<variant>/input` data (with or without a `tasks/` prefix). |
| `GBENCH_ALE_TASK_SET` | `v1.1` | Task subset: `v1.1` (`selected_tasks/full.txt`, 122), `cpu` (`cpu.txt`, 119), or `docker` (`docker_support.txt`, 78 Docker-compatible Linux tasks; subsets mark `leaderboard_comparable=False`). |
| `GBENCH_ALE_IMAGE` | `gbench-agents-last-exam:2e91edd3` | Local orchestrator image name (must carry `org.gbench.ale_harness=3`). |
| `GBENCH_ALE_SANDBOX_IMAGE` | `agentslastexam/ale-ubuntu22-docker:v1.1@sha256:0b223c50...` | Pinned task sandbox Docker image checked upfront by preflight. |
| `GBENCH_AGENTS_LAST_EXAM_TEMPERATURE` | *(run rule)* | Override sampling temperature for `agents_last_exam` only (upstream `terminus_2` default is `0.7`). |
