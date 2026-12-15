## Summary

<!-- Briefly describe what this PR changes and why. -->

Fixes #

## Type of Change

- [ ] Bug fix
- [ ] New feature or eval suite
- [ ] Documentation or Web UI update
- [ ] Refactor or CI / tooling improvement

## Verification

<!-- List the tests, linters, or live model runs you executed. -->

- [ ] Targeted unit tests: `pytest ...`
- [ ] Live endpoint or GPU run (required for new eval suites, runners, or serving changes)

## Checklist

- [ ] Google CLA signed (`cla/google`)
- [ ] Code passes `ruff check gbench/` and `bash scripts/check_no_leaks.sh`
- [ ] If adding or modifying eval suites: `python -m gbench.runners.eval_suites.canonical_sync --check` passes and upstream dataset license/pin metadata is documented
- [ ] If adding or changing CLI flags: `docs/cli-reference.md` is updated
- [ ] If modifying `web/src/`: `npm --prefix web run lint && npm --prefix web run build` was run and `gbench/web/static/` is committed
- [ ] If changing dependencies in `pyproject.toml`: `uv lock` was run and `uv.lock` is committed
