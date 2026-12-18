# `babyvision`: BabyVision (Early Visual Reasoning)

**Pillar:** `6. MULTIMODAL VISION & GROUNDING`
**Dataset:** `UnipatAI/BabyVision` @ `849cbeea2b1d00ad334e9e1e2b49a1960c9ff3f3` (`split="train"`, 388 tasks, MIT)
**Runner:** `gbench/third_party/eval_suites/babyvision.py`

## Protocol & Scoring
- Follows the verbatim `UniPat-AI/BabyVision` (`babyvision_eval/`) prompt format (`format_choices` for MCQ rows + `\boxed{Answer}` suffix).
- Extracts the last `\boxed{...}` (supporting nested braces) or `<|begin_of_box|>...<|end_of_box|>`.
- Grades extracted answers with the verbatim `LLM_JUDGE_PROMPT` (`True`/`False`) over gbench's Gemini judge cascade (`leaderboard_comparable=False`), reporting overall accuracy and per-`type` breakdown (`by_type`).

## Prerequisites
- Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for the Gemini judge cascade.

## Example
```bash
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals babyvision --eval-limit 10 --max-output-tokens 65536
```
