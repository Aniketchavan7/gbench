# SWE-Atlas QnA Evaluation Setup Guide

> **Docker setup:** this suite runs one Docker Compose container/network per task and can exhaust the
> Docker address pool at high `--sandboxes`. See [docker-sandboxes.md](docker-sandboxes.md)
> for the recommended `default-address-pools` config and pre-run prune.

## Overview
`swe_atlas_qna` evaluates repository-scale codebase comprehension and technical Q&A on Scale AI's
**SWE-Atlas QnA** benchmark (124 tasks, Harbor Hub
`scale-ai/swe-atlas-qna@sha256:0e26bc0313ae2fc6f912b67b928e648c7f20d17d91f765f702a93042ce5be0e4`, v1.0.0).

## Prerequisites
1. **Harbor 0.28.0 harness image** (`gbench-terminal-bench:harbor-0.28.0`, see [terminal_bench.md](terminal_bench.md)):
   ```bash
   docker build -t gbench-terminal-bench:harbor-0.28.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker
   ```
2. **Gemini API key (`GEMINI_API_KEY` or `GEMINI_API_KEYS`):** SWE-Atlas QnA scores each task's `/app/answer.md`
   with an LLM rubric judge (`JUDGE_VOTES=3`). gbench runs a host-side `GeminiRelay` on Docker's
   auto-detected bridge gateway (`<gateway>:<port>/v1beta/openai`) and passes only a per-run placeholder
   key to `--verifier-env`; no real Gemini key ever enters the harness or task container. Judge relay
   failures fail closed (`infra_required` on a 100% outage or unreachable relay; partial failures
   recorded under `harness_errors["judge_relay"]` with `status="completed_with_errors"`).

## Protocol, Comparability & Knobs
- **Trials per task (`-k`):** `3` by default (`scaleapi/SWE-Atlas` protocol).
- **Comparability:** Marked `leaderboard_comparable=False` because gbench scores via Gemini (`GeminiRelay`)
  and runs Terminus-2 (whereas the upstream Scale AI leaderboard uses `openai/gpt-6.1-sol` as judge and
  Claude Code / Codex scaffolds).
- **`GBENCH_SWE_ATLAS_DATASET_DIR`:** Optional local Harbor task directory (e.g., `data/qa` from
  `scaleapi/SWE-Atlas@b3cdddf44414c0ccca50c6e89fe978bb4d844d26`, v1.1) run via `harbor run -p <dir>` mounted
  read-only.
- **`GBENCH_SWE_ATLAS_JUDGE_VOTES`:** Majority-vote count forwarded as `JUDGE_VOTES` (default `3`).
- **Shared Harbor knobs:** `GBENCH_TB_PARSER`, `GBENCH_TB_TURN_MAX_TOKENS`, `GBENCH_TB_TIMEOUT_MULTIPLIER`,
  `GBENCH_TB_CONTAINER_THREADS`, `GBENCH_TB_SALVAGE_PATCH`, `GBENCH_TB_KEEP_JOBS_DIR` (see [env-knobs.md](env-knobs.md)).

## Running
```bash
GEMINI_API_KEY=... gbench --evals swe_atlas_qna --remote-endpoint http://127.0.0.1:8000/v1 --models <model> --tokenizer <model> --thinking --max-output-tokens 65536 --sandboxes 4
```
