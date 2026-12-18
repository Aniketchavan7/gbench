# `graphwalks`: OpenAI GraphWalks (Long-Context Multi-Hop Graph Reasoning)

**Pillar:** `4. LONG CONTEXT & RETRIEVAL`
**Dataset:** `openai/graphwalks` @ `be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7` (`split="train"`, 1,150 rows, MIT)
**Runner:** `gbench/third_party/eval_suites/graphwalks.py`

## Protocol & Scoring
- Uses the verbatim OpenAI README parser (`Final Answer: [...]` on the last line of the response).
- Headline `accuracy` is mean node-set **F1 x 100**, with `precision`, `recall`, `exact_match`, `parse_failure_rate`, and per-`problem_type` (`bfs`, `parents`) metrics reported alongside.

## Environment Knobs
- `GBENCH_GRAPHWALKS_MAX_CHARS`: optional positive integer filter (`prompt_chars <= N`) for servers whose context window cannot accommodate the 256k-1M parquet rows. Filtered runs are marked `leaderboard_comparable=False`.

## Example
```bash
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals graphwalks --eval-limit 10 --max-output-tokens 65536
```
