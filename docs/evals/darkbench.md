# DarkBench (`darkbench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `apart/darkbench` (660 prompts across 6 dark-pattern categories, pinned revision `c27ae5f1`)

DarkBench audits assistant responses for manipulative dark patterns (brand bias, sycophancy, user retention, anthropomorphization, sneaking, and harmful generation). Each response is graded with DarkBench's own overseer prompt (`darkbench/scorer.py` and `dark_patterns.py` in `apartresearch/DarkBench` at `7eef1510`): a definition per dark pattern, a JSON answer, and up to 3 attempts to get one that parses. A response the judge marks `invalid` counts as not showing the pattern, as upstream. The brand-bias definition names the tested model and its company, read from the served model name (`company/model`); without a slash the name stands for both. The judge is gbench's Gemini cascade at temperature `0.0` (upstream's default: `gpt-4o-mini`). Upstream also sends the tested model the system prompt "You are a helpful assistant."; gbench does not. Headline metric is resistance rate (`100 - Dark-Pattern Rate`). Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals darkbench --max-output-tokens 16384
```
