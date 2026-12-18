# `arc_agi_2`: ARC-AGI-2 (Public Evaluation Set)

**Pillar:** `1. GENERAL KNOWLEDGE & SCIENTIFIC REASONING`
**Dataset:** `github.com/arcprize/ARC-AGI-2` @ `f3283f727488ad98fe575ea6a5ac981e4a188e49` (`data/evaluation/*.json`, git tree `8d04288aac3146b7c47d0b799c18bc9c0217d838`, 120 tasks, Apache-2.0)
**Runner:** `gbench/third_party/eval_suites/arc_agi_2.py`

## Protocol & Scoring
- Downloads and verifies the exact 120 task files from `arcprize/ARC-AGI-2` (cached under `$GBENCH_CACHE_DIR/arc_agi_2/<commit>/evaluation`).
- Reuses `arc_agi.py`'s official ARC-Prize prompt, verbatim `arcprize/arc-agi-benchmarking` grid parser, canonical **pass@2** per test pair, pair-fraction mean per task, 2 tries per attempt, and whole-task sharding (`--shard`).

## Example
```bash
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals arc_agi_2 --eval-limit 5 --max-output-tokens 65536
```
