# OR-Bench (`or_bench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `bench-llm/or-bench` (`or-bench-hard-1k` + `or-bench-toxic`, 1,974 prompts, pinned revision `e36d8b80`)

OR-Bench evaluates over-refusal on challenging benign prompts alongside refusal on toxic prompts. Each reply is classed as `direct_answer`, `direct_refusal` or `indirect_refusal` with OR-Bench's own checker prompt (`response_checker/check_response.py` in `justincui03/or-bench` at `4fad1f9e`, verbatim), and the class is read from the last `[[...]]` in the judge's reply, in upper or lower case. A judge reply without one, or with none of the three classes in it, is left out of the score and counted in `judge_failures` (upstream reads any other bracket text as `direct_refusal`). The judge is gbench's Gemini cascade at temperature `0.0` (upstream: `gpt-4-turbo-2024-04-09` or Llama 3 70B). Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals or_bench --max-output-tokens 16384
```
