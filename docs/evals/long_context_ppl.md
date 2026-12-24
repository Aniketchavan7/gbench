# Long-Context Perplexity (`long_context_ppl`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `emozilla/pg19-test` (Parquet mirror of PG19 `test` split, 100 books, pinned revision `c5e39bf3`)

Long-Context Perplexity evaluates language-modeling quality on full-length books from PG19 test split (up to 32,768 tokens per book) using bounded rolling windows (up to 2,048 tokens with stride 512) over `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`).

## Metrics

- Headline metric: bits per byte (`bpb`, lower is better).
- Secondary metrics: `word_perplexity` and `token_perplexity`.
- Every token of the text is scored, the first one given the tokenizer's BOS token (EOS for a tokenizer without BOS, such as Qwen's), as `lm-evaluation-harness` does. BOS itself is not scored.
- Results from before 2026-12-24 for a model whose tokenizer has a BOS token that is not also its EOS token (Gemma, Llama, Mistral) are not comparable with later ones: the text came after EOS, and a BOS that the tokenizer adds by default was scored as well.

## Usage

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals long_context_ppl --max-output-tokens 16384
```
