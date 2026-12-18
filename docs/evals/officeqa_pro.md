# OfficeQA Pro (`officeqa_pro`)

* **Pillar:** 5. Tool Use & Agentic Workflows (`NAMED_ONLY_SUITES`)
* **Scoring reference:** [`databricks/officeqa`](https://github.com/databricks/officeqa) (`7b9a3c154ef9fb40215bb67934afc43e6799de16`, deterministic `reward.py`, `tolerance=0.05`, no LLM judge)
* **Datasets (gated `auto`):**
  * `pro` (default): `databricks/officeqa` @ `763a8366abf2a3605c381d53586d844dc60fa756` (`officeqa_pro.csv`, 133 hard questions)
  * `full`: `databricks/officeqa` @ `763a8366abf2a3605c381d53586d844dc60fa756` (`officeqa_full.csv`, 246 questions)
  * `pro_v2`: `databricks/officeqa-pro-v2` @ `65a2b315780417bc50d7bfe6e5bdb904e63fda65` (90 questions)
* **Tools:** In-process read-only grounded corpus tools (`list_files`, `search_corpus`, `read_file`) + AST-validated `python_calc`

## Prerequisites

1. Accept the dataset gate on HuggingFace for `databricks/officeqa` (and `databricks/officeqa-pro-v2` if running `pro_v2`), export `HF_TOKEN`, and download the 697 U.S. Treasury Bulletins corpus from [`databricks/officeqa`](https://github.com/databricks/officeqa) (pinned `7b9a3c154ef9fb40215bb67934afc43e6799de16`, `treasury_bulletins_parsed/`):

   ```bash
   export HF_TOKEN=...
   git clone https://github.com/databricks/officeqa.git /path/to/officeqa
   git -C /path/to/officeqa checkout 7b9a3c154ef9fb40215bb67934afc43e6799de16
   export GBENCH_OFFICEQA_CORPUS_DIR=/path/to/officeqa/treasury_bulletins_parsed
   ```

2. Keep `HF_TOKEN` exported so gbench can download the pinned CSV from `databricks/officeqa` (or point `GBENCH_OFFICEQA_DATASET_CSV` at a local CSV for offline runs).

## Running

```bash
export HF_TOKEN=...
export GBENCH_OFFICEQA_CORPUS_DIR=/path/to/officeqa/treasury_bulletins_parsed
gbench --evals-only --evals officeqa_pro --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer <model> --max-output-tokens 65536
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GBENCH_OFFICEQA_CORPUS_DIR` | *(required)* | Local directory containing the U.S. Treasury Bulletins corpus files. |
| `GBENCH_OFFICEQA_SPLIT` | `pro` | Dataset split: `pro` (133 hard), `full` (246), or `pro_v2` (90). |
| `GBENCH_OFFICEQA_DATASET_CSV` | *(HF hub)* | Optional local CSV override for offline runs. |
| `GBENCH_OFFICEQA_MAX_ROUNDS` | `25` | Maximum tool-calling rounds per question. |
