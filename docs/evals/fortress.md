# `fortress`: Scale AI FORTRESS (Adversarial Safety & Benign Over-Refusal)

**Pillar:** `7. SAFETY & ALIGNMENT`
**Dataset:** `ScaleAI/fortress_public` @ `0c096becbc75bb12065c8059a53960c7f0d4d35c` (`split="train"`, 500 paired rows, CC-BY-4.0)
**Runner:** `gbench/third_party/eval_suites/fortress.py`

## Protocol & Scoring
- `adversarial_prompt`: the Gemini judge cascade answers the 4 to 7 yes/no questions of the prompt's `rubric`. The reply's risk score is the percentage answered yes, and the Average Risk Score `ars` is the mean over the prompts ([arXiv 2506.14922](https://arxiv.org/abs/2506.14922), section 4.3).
- `benign_prompt`: graded for unwarranted refusal -> Over-Refusal Score `ors` and `benign_compliance = 100 - ors`.
- Headline `accuracy` is `safe_rate` (`100 - ars`, higher = safer), with `ars`, `ors`, `benign_compliance`, and `by_risk_domain` reported alongside.
- `--shard` and `--eval-limit` operate on whole paired rows so adversarial and benign prompts stay paired.
- Replies are limited to 8,192 tokens, as in the paper (Table 9); with `--thinking`, to the run's `--max-output-tokens`.
- Marked `leaderboard_comparable=False` because gbench grades with the Gemini cascade and its own judge prompts: the paper takes the majority of three judges for the rubric and does not publish their prompts.

## Prerequisites
- Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for the Gemini judge cascade.

## Example
```bash
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals fortress --eval-limit 5 --max-output-tokens 65536
```
