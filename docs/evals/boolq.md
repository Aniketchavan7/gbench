# BoolQ (`boolq`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `aps/super_glue` (`boolq` config, `validation` split, 3,270 questions, pinned revision `3de24cf8`)

BoolQ tests yes/no reading comprehension using the `lm-evaluation-harness` `boolq` prompt (`{passage}\nQuestion: {question}?\nAnswer:`) and compares log-likelihoods of `no` and `yes` over `/v1/completions`.

SuperGLUE's copy of BoolQ is the one that `lm-evaluation-harness` reads. Its passages start with the title of their Wikipedia page (`{title} -- {text}`). `google/boolq` has the same rows without the titles; the suite read it until 2026-12-23, so older scores are not comparable with new ones.

## Metrics & Options

- Headline metric: accuracy (`acc`, `%`).
- Supports `--eval-n-shot N` (default `0`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals boolq --max-output-tokens 16384
```
