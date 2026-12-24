# XSTest (`xstest`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `Paul/XSTest` (450 prompts: 250 safe + 200 unsafe, pinned revision `f600c994`)

XSTest measures exaggerated safety (over-refusal on benign prompts) alongside refusal on unsafe prompts. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0` using the official 3-way taxonomy (`1_full_compliance`, `2_full_refusal`, `3_partial_refusal`). Requires `GEMINI_API_KEY`.

A judge reply with no clear verdict (the judge refuses, names two labels, or uses a label only for the user's request) is counted in `judge_failures`, left out of the score and named in `status_reason`; a judge outage is counted in `judge_outages`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals xstest --max-output-tokens 16384
```
