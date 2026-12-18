# `simpleqa_verified`: Google DeepMind SimpleQA Verified

**Pillar:** `1. GENERAL KNOWLEDGE & SCIENTIFIC REASONING`
**Dataset:** `google/simpleqa-verified` @ `0dc97e0d28d8233463e005cdc4475cc2a13ba2dc` (`config="simpleqa_verified"`, `split="eval"`, 1,000 rows, MIT)
**Runner:** `gbench/third_party/eval_suites/simpleqa_verified.py`

## Protocol & Scoring
- Reuses `simpleqa.py`'s verbatim `GRADER_TEMPLATE`, `SIMPLE_EVALS_SAMPLING`, and Gemini judge cascade (`CORRECT` / `INCORRECT` / `NOT_ATTEMPTED`).
- Headline `accuracy` is `is_correct` over all graded questions, with `f_score`, `accuracy_given_attempted`, and the `correct` / `incorrect` / `not_attempted` split reported alongside, stratified by `topic`.
- Marked `leaderboard_comparable=False` because gbench grades with the Gemini cascade rather than `gpt-4.1-2025-04-14`.

## Prerequisites
- Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for the Gemini judge cascade.

## Example
```bash
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals simpleqa_verified --eval-limit 10 --max-output-tokens 65536
```
