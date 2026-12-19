# Terminal-Bench 4 (v4.1.0) Evaluation Setup Guide

> **Docker setup:** this suite runs one Docker Compose container/network per task and can exhaust the
> Docker address pool at high `--sandboxes`. See [docker-sandboxes.md](docker-sandboxes.md)
> for the recommended `default-address-pools` config and pre-run prune.

## Overview
`terminal_bench_4` evaluates autonomous agent execution on the **Terminal-Bench 4 (v4.1.0)** benchmark
(66 tasks, Harbor Hub `terminal-bench/terminal-bench@sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da`).

## Prerequisites
`terminal_bench_4` reuses the exact same locally built **Harbor 0.28.0** harness image as `terminal_bench`
(`gbench-terminal-bench:harbor-0.28.0`, see [terminal_bench.md](terminal_bench.md)):

```bash
docker build -t gbench-terminal-bench:harbor-0.28.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker
```

The canonical 66-task suite also includes 3 GPU-requiring tasks (`fp8-rmsnorm-gemm`,
`jax-speedrun-gpu`, and `math-eval-grader`). Unless `GBENCH_TB4_CPU_ONLY=1` is set, preflight
verifies that Docker can allocate an NVIDIA GPU (`nvidia-container-toolkit` configured for
Docker); hosts without Docker GPU passthrough fail closed upfront.

On Debian/Ubuntu hosts (after configuring the official NVIDIA Container Toolkit apt repository;
see https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
enable NVIDIA GPU passthrough for Docker with:

```bash
sudo apt-get install -y nvidia-container-toolkit && \
  sudo nvidia-ctk runtime configure --runtime=docker && \
  sudo systemctl restart docker
```

Verify Docker GPU allocation before running `terminal_bench_4`:

```bash
docker run --rm --gpus driver=nvidia,count=1 --entrypoint nvidia-smi gbench-terminal-bench:harbor-0.28.0
```

Hosts without NVIDIA GPUs (or without Docker GPU passthrough) can opt into the 63-task
CPU-only package via `GBENCH_TB4_CPU_ONLY=1` (`leaderboard_comparable=False`).

## Protocol & Knobs
- **Trials per task (`-k`):** `5` by default (`SUBMIT.md` leaderboard minimum). An explicit `--attempt-count` above `5` raises it; lower values keep `5`.
- **Sampling:** Terminus-2 with `temperature=1.0` under `--thinking` (`0.0` without), `parser_name="json"`, `max_tokens` set to the run's `--max-output-tokens` by gBench's relay (`AGENT_MAX_TOKENS_SUITES`; set `GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0` to omit it as upstream does), `--agent-timeout-multiplier 1.0`, and `--max-retries 3`. Upstream tasks carry no `max_episodes` cap and have agent timeouts up to 8 hours (`28,800` s) per trial.
- **Verifier:** Deterministic per-task test suites (no LLM judge).
- **Opt-in CPU-only mode (`GBENCH_TB4_CPU_ONLY=1`):** switches to the official 63-task CPU-only package
  `terminal-bench/terminal-bench-cpu-only@sha256:ff571d9450cd190a7c4b3b5e0d53cb287943c3de493a3c443efceeaf2c7a7a73`
  (omits the 3 GPU tasks `fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, and `math-eval-grader`). CPU-only runs
  are marked `leaderboard_comparable=False`.
- **Shared Harbor knobs:** `GBENCH_TB_PARSER`, `GBENCH_TB_TURN_MAX_TOKENS`, `GBENCH_TB_TIMEOUT_MULTIPLIER`,
  `GBENCH_TB_CONTAINER_THREADS`, `GBENCH_TB_SALVAGE_PATCH`, `GBENCH_TB_KEEP_JOBS_DIR` (see [env-knobs.md](env-knobs.md)).

## Running
```bash
gbench --evals terminal_bench_4 --remote-endpoint http://127.0.0.1:8000/v1 --models <model> --tokenizer <model> --thinking --max-output-tokens 65536 --sandboxes 4
```
