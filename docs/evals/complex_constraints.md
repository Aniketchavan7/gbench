# `complex_constraints`: Surge AI ComplexConstraints (v1.1)

**Pillar:** `1. GENERAL KNOWLEDGE & SCIENTIFIC REASONING` (in `NAMED_ONLY_SUITES`; omitted from `--evals all`)
**Dataset:** `surgeai/ComplexConstraints-v1.1` @ `13a702ac6ea99312064f909cf6e001d5bc5c589a` (75 tasks, CC-BY-4.0, Harbor format; the full 75-task bundle is private/restricted and only 2 sample tasks are public on Hugging Face; marked `gated=True` in `licenses.py`, skipped by `--exclude-gated`)
**Runner:** `gbench/third_party/eval_suites/complex_constraints.py` (Harbor 0.28.0 via `gbench-terminal-bench:harbor-0.28.0`)

## Protocol & Scoring
- Runs 1 trial per task in isolated Harbor 0.28.0 Docker sandboxes via `terminal_bench.run_harbor_suite` with `-p <GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR>` mounted read-only.
- The verifier runs `harbor-rewardkit` against gbench's host-side `GeminiRelay` on Docker's bridge gateway (`--verifier-env GEMINI_API_KEY=<placeholder>`, `GEMINI_API_BASE=http://<gateway>:<port>/v1beta`, `REWARDKIT_JUDGE=gemini/<model>`); real Gemini keys never enter the container.
- Judge relay failures fail closed rather than scoring as `0`: a 100% relay outage or unreachable relay raises `infra_required`, and partial judge failures are recorded under `harness_errors["judge_relay"]` with `status="completed_with_errors"`.

## Prerequisites & Environment Knobs
- Docker daemon + local `gbench-terminal-bench:harbor-0.28.0` image (see [terminal_bench.md](terminal_bench.md) and [toolchains.md](toolchains.md)):
  ```bash
  docker build -t gbench-terminal-bench:harbor-0.28.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker
  ```
- `GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR`: required path to the locally provisioned 75-task Harbor directory (`<dir>/<task>/task.toml`).
- `GBENCH_COMPLEX_CONSTRAINTS_ALLOW_SAMPLE=1`: opt-in flag allowing `<75` tasks (e.g., the 2 public HuggingFace sample tasks; marks `leaderboard_comparable=False`).
- `GEMINI_API_KEY` or `GEMINI_API_KEYS` for the `GeminiRelay`.
- **Known upstream task-image note (`13a702ac`):** the public sample tasks'
  `environment/Dockerfile` pipes the unpinned `https://opencode.ai/install` script with
  `VERSION=1.18.14`; if upstream's live installer changes the expected tarball layout
  (`package/bin/opencode`), the task image build fails with `exit code 1` and gbench reports
  `infra_required`.

## Example
```bash
export GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR=/path/to/complex-constraints-v1.1
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals complex_constraints --eval-limit 5 --max-output-tokens 65536
```
