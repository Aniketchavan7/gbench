# DeepSWE (`deepswe`)

* **Pillar:** 3. Coding & Algorithmic Design (`NAMED_ONLY_SUITES`)
* **Upstream dataset:** [`datacurve/deep-swe`](https://huggingface.co/datasets/datacurve/deep-swe) (`6d6f134460c137e24c6bb7e1e69954116ea9dbb3`, 113 Harbor-format tasks, gated `auto`)
* **Reference harness:** [`datacurve-ai/pier`](https://github.com/datacurve-ai/pier) (`b26211ed2bbee6d145f6b8c5b80e39f18b296f08`)
* **Harness in gbench:** Harbor `0.28.0` (`gbench-terminal-bench:harbor-0.28.0`) with Terminus-2
* **Scoring:** 100% deterministic per-task `tests/test.sh` + `test.patch` verifier (pass@1, no LLM judge)

## Prerequisites

1. Build the local Harbor `0.28.0` image (`gbench-terminal-bench:harbor-0.28.0`; see [toolchains.md](toolchains.md) and [docker-sandboxes.md](docker-sandboxes.md)):

   ```bash
   docker build -t gbench-terminal-bench:harbor-0.28.0 \
     -f gbench/docker/terminal_bench.Dockerfile \
     gbench/docker
   ```

2. Accept the dataset gate on HuggingFace for `datacurve/deep-swe`, export `HF_TOKEN`, and download the pinned revision locally:

   ```bash
   export HF_TOKEN=...
   huggingface-cli download datacurve/deep-swe \
     --repo-type dataset \
     --revision 6d6f134460c137e24c6bb7e1e69954116ea9dbb3 \
     --local-dir /path/to/deep-swe
   ```

3. Export `GBENCH_DEEPSWE_DATASET_DIR=/path/to/deep-swe` (either the repo root containing `tasks/<task>/task.toml` or the `tasks/` directory itself).

## Running

`deepswe` is in `NAMED_ONLY_SUITES` (omitted from `--evals all`):

```bash
export GBENCH_DEEPSWE_DATASET_DIR=/path/to/deep-swe
gbench --evals-only --evals deepswe --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --max-output-tokens 65536 --sandboxes 4
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_DEEPSWE_DATASET_DIR` | *(required)* | Local path to the provisioned DeepSWE Harbor tasks (`<task>/task.toml` or `tasks/<task>/task.toml`). |
| `GBENCH_DEEPSWE_ALLOW_SAMPLE` | `0` | Set to `1` to allow running fewer than 113 tasks (marks `leaderboard_comparable=False`). |
| `GBENCH_DEEPSWE_TEMPERATURE` | *(run rule)* | Override sampling temperature for `deepswe` only. |
