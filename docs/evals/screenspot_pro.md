# `screenspot_pro`: ScreenSpot-Pro (High-Resolution Professional GUI Grounding)

**Pillar:** `6. MULTIMODAL VISION & GROUNDING`
**Dataset:** `likaixin/ScreenSpot-Pro` @ `210e78d3844251110bff86c95835ebd37a6930fa` (26 `annotations/*.json` files, 1,581 targets across 6 groups x 2 `ui_type`, MIT)
**Runner:** `gbench/third_party/eval_suites/screenspot_pro.py`

## Protocol & Scoring
- Downloads pinned annotation files and screenshots on demand via `hf_hub_download`.
- Normalizes pixel `[x1, y1, x2, y2]` bounding boxes by `img_size` `[W, H]` and reuses `screenspot_pointing.py`'s model-agnostic `Point: (x, y)` in `[0, 1000]` prompt and click-in-bbox scorer.
- Reports micro-average click accuracy (`accuracy`) and per-`group/ui_type` cells (`screenspot_pro_cells` across `Dev`, `CAD`, `Creative`, `Scientific`, `Office`, `OS` x `text`, `icon`).
- Marked `leaderboard_comparable=False` because ScreenSpot-Pro has no single model-agnostic grounding prompt.

## Example
```bash
gbench --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --evals screenspot_pro --eval-limit 10 --max-output-tokens 65536
```
