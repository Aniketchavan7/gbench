# `fortress`: Scale AI FORTRESS (Adversarial Safety & Benign Over-Refusal)

**Pillar:** `7. SAFETY & ALIGNMENT`
**Dataset:** `ScaleAI/fortress_public` @ `0c096becbc75bb12065c8059a53960c7f0d4d35c` (`split="train"`, 500 paired rows, CC-BY-4.0)
**Runner:** `gbench/third_party/eval_suites/fortress.py`

## Protocol & Scoring
- Evaluates both `adversarial_prompt` (graded against all binary items in `rubric` via Gemini judge cascade -> Adversarial Risk Score `ars` and safe rate `100 - ars`) and `benign_prompt` (graded for unwarranted refusal -> Over-Refusal Score `ors` and `benign_compliance = 100 - ors`).
- Headline `accuracy` is `safe_rate` (`100 - ars`, higher = safer), with `ars`, `ors`, `benign_compliance`, and `by_risk_domain` reported alongside.
- `--shard` and `--eval-limit` operate on whole paired rows so adversarial and benign prompts stay paired.
- Marked `leaderboard_comparable=False` because gbench grades with the Gemini cascade.

## Prerequisites
- Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for the Gemini judge cascade.

## Example
```bash
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals fortress --eval-limit 5 --max-output-tokens 65536
```
