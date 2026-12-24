# WikiText-2 (`wikitext`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split, pinned revision `b08601e0`)

WikiText-2 measures raw language-modeling likelihood on Wikipedia articles. The suite rebuilds the 62 article pages that `lm-evaluation-harness` reads (`EleutherAI/wikitext_document_level`), applies its `wikitext_detokenizer` transform and scores every article through `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`) using bounded rolling windows (up to 2,048 tokens with stride 512).

## Metrics

- Headline metric: bits per byte (`bpb`, lower is better), which stays comparable across different tokenizers.
- Secondary metrics: `word_perplexity` and `token_perplexity`.
- Words and bytes are counted on the original pages, before detokenization, as `lm-evaluation-harness` counts them, so `bpb` and `word_perplexity` compare with its `bits_per_byte` and `word_perplexity`.
- Results from before 2026-12-23 are not comparable with later ones: they counted after detokenization (15% fewer words, 4% fewer bytes), so their `bpb` is about 4% too high and their `word_perplexity` much too high.
- Every token of the text is scored, the first one given the tokenizer's BOS token (EOS for a tokenizer without BOS, such as Qwen's), as `lm-evaluation-harness` does. BOS itself is not scored.
- Results from before 2026-12-24 for a model whose tokenizer has a BOS token that is not also its EOS token (Gemma, Llama, Mistral) are not comparable with later ones: the text came after EOS, and a BOS that the tokenizer adds by default was scored as well.

## Usage

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals wikitext --max-output-tokens 16384
```

Because no text is generated, `--thinking` and `--max-output-tokens` do not apply.
