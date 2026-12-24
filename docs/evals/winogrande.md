# WinoGrande (`winogrande`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `allenai/winogrande` (`winogrande_xl`, `validation` split, 1,267 questions, pinned revision `01e74176`)

WinoGrande evaluates coreference resolution using the `lm-evaluation-harness` partial-evaluation protocol. For each sentence containing `_`, the runner substitutes `option1` and `option2` into the prefix and compares the log-likelihood of the shared suffix after `_` over `/v1/completions`. One space joins the option and the suffix, as in the harness. Until 2026-12-23 the suite sent the two spaces that the dataset has in 6 of the questions, so an older score can differ by up to 0.47 points.

## Metrics & Options

- Headline metric: accuracy (`acc`, `%`).
- Supports `--eval-n-shot N` (default `0`; set `5` for 5-shot).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals winogrande --eval-n-shot 5 --max-output-tokens 16384
```
