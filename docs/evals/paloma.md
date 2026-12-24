# Paloma (`paloma`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `allenai/paloma` (gated Hugging Face dataset, pinned revision `65cd6fc5`)

Paloma measures tokenizer-independent bits per byte across eight validation domains (`c4_en`, `m2d2_s2orc_unsplit`, `m2d2_wikipedia_unsplit`, `manosphere_meta_sep`, `mc4`, `ptb`, `redpajama`, and `wikitext_103`). Each document is scored through `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`) using bounded rolling windows (up to 2,048 tokens with stride 512).

## Prerequisites

Accept the dataset terms on Hugging Face (`https://huggingface.co/datasets/allenai/paloma`) and export `HF_TOKEN` before running.

## Metrics

- Headline metric: `macro_bpb` across domains (lower is better).
- Secondary metrics: `micro_bpb`, `token_perplexity`, and per-domain BPB in `category_accuracy`.
- Every token of the text is scored, the first one given the tokenizer's BOS token (EOS for a tokenizer without BOS, such as Qwen's), as `lm-evaluation-harness` does. BOS itself is not scored.
- Results from before 2026-12-24 for a model whose tokenizer has a BOS token that is not also its EOS token (Gemma, Llama, Mistral) are not comparable with later ones: the text came after EOS, and a BOS that the tokenizer adds by default was scored as well.

## Usage

```bash
HF_TOKEN=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals paloma --max-output-tokens 16384
```
