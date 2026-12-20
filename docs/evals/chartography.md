# Chartography (v1.1) Evaluation Setup Guide

> **Named-only suite:** `chartography` is omitted from `--evals all` because the full 100-task Harbor
> dataset (`surgeai/Chartography-v1.1`, commit `af22460580c2e04317a5c0050893d80d4078b936`,
> public sample licensed `CC-BY-4.0`) is private and must be provisioned locally. It is marked
> `gated=True` in `licenses.py` (skipped by `--exclude-gated`). Run it explicitly with
> `--evals chartography`.

> **Docker setup:** this suite runs one Docker Compose container/network per task and can exhaust the
> Docker address pool at high `--sandboxes`. See [docker-sandboxes.md](docker-sandboxes.md)
> for the recommended `default-address-pools` config and pre-run prune.

## Overview
`chartography` evaluates multimodal visual chart generation, inspection, and critique on Surge AI's
**Chartography v1.1** benchmark (100 Harbor-format tasks, 1 trial per task).

## Prerequisites
1. **Harbor 0.28.0 harness image** (`gbench-terminal-bench:harbor-0.28.0`, see [terminal_bench.md](terminal_bench.md)):
   ```bash
   docker build -t gbench-terminal-bench:harbor-0.28.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker
   ```
2. **Provisioned Harbor dataset directory (`GBENCH_CHARTOGRAPHY_DATASET_DIR`):** Point this variable at a
   local directory containing the 100 Harbor task subdirectories (`<dir>/<task>/task.toml`). The runner
   fails closed (`infra_required`) if unset, missing, empty, or holding fewer than 100 tasks unless
   `GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE=1` is set (e.g., to smoke-test the 2 public HuggingFace sample tasks,
   which marks the run `leaderboard_comparable=False`).
3. **Gemini API key (`GEMINI_API_KEY` or `GEMINI_API_KEYS`):** Chartography's verifier runs
   `harbor-rewardkit==0.1.7` (`judge.toml`). gbench starts a host-side `GeminiRelay` on Docker's default
   bridge gateway (`<gateway>:<port>`) and passes only `--verifier-env GEMINI_API_KEY=<placeholder>`,
   `GEMINI_API_BASE=http://<gateway>:<port>/v1beta`, and `REWARDKIT_JUDGE=gemini/<model>`; no real Gemini key
   ever enters the harness or task container. Judge relay failures fail closed (`infra_required` on a
   100% outage or unreachable relay; partial failures recorded under `harness_errors["judge_relay"]`
   with `status="completed_with_errors"`).

## Protocol & Knobs
- **Trials per task (`-k`):** `1` by default.
- **`GBENCH_CHARTOGRAPHY_DATASET_DIR`:** Required local path to provisioned Chartography Harbor tasks.
- **`GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE=1`:** Opt-in override allowing fewer than 100 tasks (non-comparable).
- **Shared Harbor knobs:** `GBENCH_TB_PARSER`, `GBENCH_TB_TURN_MAX_TOKENS`, `GBENCH_TB_TIMEOUT_MULTIPLIER`,
  `GBENCH_TB_CONTAINER_THREADS`, `GBENCH_TB_SALVAGE_PATCH`, `GBENCH_TB_KEEP_JOBS_DIR` (see [env-knobs.md](env-knobs.md)).

## Running
```bash
GEMINI_API_KEY=... GBENCH_CHARTOGRAPHY_DATASET_DIR=/path/to/chartography-tasks \
  gbench --evals chartography --remote-endpoint http://127.0.0.1:8000/v1 --models <model> --tokenizer <model> --thinking --max-output-tokens 65536 --sandboxes 4
```
