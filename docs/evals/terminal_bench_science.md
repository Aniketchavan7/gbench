# Terminal-Bench Science (v0.1.0) Evaluation Setup Guide

> **Docker setup:** this suite runs one Docker Compose container/network per task and can exhaust the
> Docker address pool at high `--sandboxes`. See [docker-sandboxes.md](docker-sandboxes.md)
> for the recommended `default-address-pools` config and pre-run prune.

## Overview
`terminal_bench_science` evaluates autonomous agent execution on the **Terminal-Bench Science (v0.1.0)**
benchmark (`harbor-framework/terminal-bench-science`, Zenodo DOI `10.5281/zenodo.22110254`, 70 scientific
computing tasks, Harbor Hub
`terminal-bench-science/terminal-bench-science@sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a`).

## Prerequisites
`terminal_bench_science` reuses the locally built **Harbor 0.28.0** harness image (`gbench-terminal-bench:harbor-0.28.0`,
see [terminal_bench.md](terminal_bench.md)):

```bash
docker build -t gbench-terminal-bench:harbor-0.28.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker
```

## Protocol & Knobs
- **Trials per task (`-k`):** `5` by default.
- **Sampling:** Terminus-2 with `temperature=1.0` under `--thinking` (`0.0` without), `parser_name="json"`,
  `max_tokens` set to the run's `--max-output-tokens` by gBench's relay (`AGENT_MAX_TOKENS_SUITES`; set
  `GBENCH_AGENT_MAX_TOKENS_FROM_RUN=0` to omit it as upstream does), `--agent-timeout-multiplier 1.0`,
  and `--max-retries 3`. Upstream tasks carry no `max_episodes` cap and have agent timeouts up to
  8 hours (`28,800` s) per trial.
- **Verifier:** Deterministic per-task scientific computing tests (no LLM judge).
- **Shared Harbor knobs:** `GBENCH_TB_PARSER`, `GBENCH_TB_TURN_MAX_TOKENS`, `GBENCH_TB_TIMEOUT_MULTIPLIER`,
  `GBENCH_TB_CONTAINER_THREADS`, `GBENCH_TB_SALVAGE_PATCH`, `GBENCH_TB_KEEP_JOBS_DIR` (see [env-knobs.md](env-knobs.md)).

## Running
```bash
gbench --evals terminal_bench_science --remote-endpoint http://127.0.0.1:8000/v1 --models <model> --tokenizer <model> --thinking --max-output-tokens 65536 --sandboxes 4
```
