# `hle_diamond`: HLE-Diamond (CAIS Verified Humanity's Last Exam)

**Pillar:** `1. GENERAL KNOWLEDGE & SCIENTIFIC REASONING`
**Dataset:** `cais/hle-diamond` @ `04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23` (`split="test"`, MIT, gated)
**Runner:** `gbench/third_party/eval_suites/hle_diamond.py`

## Protocol & Scoring
- Reuses `humanitys_last_exam.py`'s exact `SYSTEM_PROMPT`, `JUDGE_PROMPT`, structured `ExtractedAnswer` schema, Wald 95% CI, and official RMS calibration error (`calib_err(beta=100)`).
- Graded by gbench's Gemini judge cascade (`GEMINI_API_KEY` / `GEMINI_API_KEYS`); marked `leaderboard_comparable=False` because upstream uses `o3-mini-2025-01-31`.

## Prerequisites
- `cais/hle-diamond` is a **gated** HuggingFace dataset. Accept the dataset terms at `https://huggingface.co/datasets/cais/hle-diamond` and export `HF_TOKEN`. Missing/unauthorized credentials fail closed (`infra_required`).
- Export `GEMINI_API_KEY` (or `GEMINI_API_KEYS`) for the Gemini judge cascade.

## Example
```bash
export HF_TOKEN=...
export GEMINI_API_KEY=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals hle_diamond --eval-limit 5 --max-output-tokens 65536
```
