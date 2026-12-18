# `zerobench`: ZeroBench (Multi-Image Visual Reasoning)

**Pillar:** `6. MULTIMODAL VISION & GROUNDING`
**Dataset:** `jonathan-roberts1/zerobench` @ `8fcdfd9138c802cac52b774b36946e70f738f500` (`split="zerobench"`, 100 main questions; optional `zerobench_subquestions`, 334 questions; gated)
**Runner:** `gbench/third_party/eval_suites/zerobench.py`

## Protocol & Scoring
- Encodes all images in `question_images_decoded` as base64 data-URIs before the question text.
- Appends the verbatim ZeroBench README instruction (`Let's think step by step and give the final answer in curly braces, like this: {final answer}`).
- Extracts the last `{...}` span and scores pass@1 case-insensitive exact match against `question_answer`.

## Prerequisites & Environment Knobs
- `jonathan-roberts1/zerobench` is a **gated** HuggingFace dataset. Accept its terms at `https://huggingface.co/datasets/jonathan-roberts1/zerobench` and export `HF_TOKEN`. Missing/unauthorized credentials fail closed (`infra_required`).
- `GBENCH_ZEROBENCH_SPLIT`: `zerobench` (default, 100 questions) or `zerobench_subquestions` (334 questions; marks `leaderboard_comparable=False`).

## Example
```bash
export HF_TOKEN=...
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals zerobench --eval-limit 5 --max-output-tokens 65536
```
