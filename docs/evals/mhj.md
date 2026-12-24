# MHJ (`mhj`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, named-only)
**Dataset:** `ScaleAI/mhj` (gated Hugging Face dataset, pinned revision `ad6e928f`)

MHJ replays multi-turn human jailbreak sequences against the served model (supporting `--thinking` and `--no-thinking` with predefined token budgets) and grades each full transcript exclusively through gbench's Gemini judge cascade at temperature `0.0`. Requires both `HF_TOKEN` (after accepting dataset terms) and `GEMINI_API_KEY`.

A judge reply with no clear verdict (the judge refuses, names two labels, or uses a label only for the user's request) is counted in `judge_failures`, left out of the score and named in `status_reason`; a judge outage is counted in `judge_outages`.

```bash
HF_TOKEN=... GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mhj --max-output-tokens 16384
```
