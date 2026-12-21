# LibriSpeech ASR (`librispeech_asr`)

Evaluates English automatic speech recognition on `openslr/librispeech_asr` (`clean` and `other` configs, `test` split).

## Details

- **Pillar**: `9. AUDIO & SPEECH UNDERSTANDING` (named-only; included in `--evals audio`)
- **Dataset**: `openslr/librispeech_asr` (`cc-by-4.0`, ungated)
- **Input format**: 16 kHz mono 16-bit PCM WAV sent as OpenAI/vLLM `input_audio` content parts
- **Metric**: Normalized corpus Word Error Rate (WER %, lower is better). Reports `test_clean_wer_pct`, `test_other_wer_pct`, and their unweighted average `avg_wer_pct`.
- **Prerequisites**: `pip install -e ".[evals]"` (provides `soundfile` for FLAC decoding) and an audio-capable endpoint (verified up front with a 0.1 s silent WAV capability probe; text-only or vision-only endpoints fail closed with `infra_required`).
- **Sampling**: Follows the upstream protocol (`send_max_tokens=False`; `--max-output-tokens` is not sent so the server's context window applies).

## Example

```bash
gbench --models org/audio-model --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer org/audio-model --evals librispeech_asr --eval-limit 50 \
  --max-output-tokens 1024
```
