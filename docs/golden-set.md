# Golden Set capability and API contract smoke test (`--golden-only`)

Tier 2 of the capability evaluation: 51 deterministic checks across two tracks (`capability` and `api_contract`).

[Back to the README](../README.md)

## Tier 2: Golden Set (`--golden-only`)

The Golden Set is a deterministic 51-case deployment check for the served model and OpenAI-compatible `/v1` stack. A healthy model and server pass every case that applies to them. Cases for a modality the model does not support are marked `not_applicable` and excluded from the denominator:

- Vision + audio checkpoint (for example `google/gemma-4-E4B-it`): 48/48 applicable (`unsupported_modality_rejection` is `not_applicable` because audio is supported).
- Vision-only checkpoint without audio (for example `google/gemma-4-26B-A4B-it`): 47/47 applicable (`audio_transcription_smoketest` and `multimodal_audio_qa` are `not_applicable`; `unsupported_modality_rejection` runs).
- Text-only checkpoint: 44/44 applicable (the 5 vision and audio cases are `not_applicable`; `unsupported_modality_rejection` runs).

A change to the cases changes the Golden Set's `scaffold_id` (see [docs/scaffold-versioning.md](scaffold-versioning.md)). The Golden Set measures a model and serving stack; it does not gate gBench's own pull requests, which are gated by the unit-test suite.

### Tracks (`--golden-track`)

Pass `--golden-track` to run either track alone or both together (`all`, the default):

- `capability` (35 cases): core text, math, code, tool calling, closed-loop multi-turn tool rollouts, structured JSON, system prompt hierarchy, safety refusal, multimodal vision/audio, and chat-template round-trips.
- `api_contract` (16 cases): OpenAI `/v1/chat/completions` serving contract checks covering request validation (4xx on bad inputs), flag enforcement (`tool_choice`, `response_format`, `stop`, `max_tokens`), SSE streaming tool-call parity, prompt token usage accounting, 34K context window canary, thinking toggle with system prompts, unsupported modality rejection, static Jinja template invariants, and a streaming agentic rollout.

Key verification mechanisms:

- Two-sided presence matching: matchers (`contains_all`, `refusal`) require expected tokens (`expected_outputs`) and forbid unwanted ones (`expected_not_contains`). Refusal markers and forbidden strings normalize typographic apostrophes (U+2019 to ASCII `'`). The paired `chat_template` cases also forbid the served model's own chat-template tokens, read from its tokenizer at run time.
- Python execution matcher (`python_exec`): for `code_canonical` and `code_debug_fix`, gBench extracts the generated Python block and executes unit-test assertions in an isolated sandbox. The code runs as a module that is not `__main__`, so its own demo or test block does not run, and the case passes only when every assertion has run: code that exits before them (`sys.exit(0)`, a `unittest.main()` block) fails.
- Closed-loop agentic rollout (`agentic_loop`): runs multi-turn tool-call loops with mock tool outputs (`agentic_multi_turn_tool_loop` non-streaming, `agentic_multi_turn_thinking_stream_loop` streaming with thinking enabled) and checks full tool execution, state carryover, and final answer correctness.
- Calendar clarification: two `agentic_loop` cases use the same request and vary the contact lookup. With one match, the model should book the event. With two matches, it should ask the user to choose and then book the event. `expected_tool_calls` scores calls to the listed tools. `forbid_tool_calls_before_followup` blocks named calls until the scripted user reply, and `followup_regex_patterns` checks the clarification before that reply is injected.
- Media: local images are sent as Base64 data URIs (`data:image/...;base64,...`) in `image_url` parts, and audio as Base64 in `input_audio` parts.
- Summary breakdown: `summary.json` records `golden_track`, `by_track`, `by_category`, `chat_template_leak_check`, and `twin_diagnostics` (per-pair causal attribution for the 4 chat-template pairs).
- Endpoint auth: sends `VLLM_API_KEY` (or `OPENAI_API_KEY`); for a remote endpoint with `GBENCH_GCP_AUTH=1` and no key it fetches a gcloud identity token (never for `localhost`, `127.0.0.1` or `0.0.0.0`).

### Capability track (35 cases)

| Case ID | Category | What it checks | Match type |
| :--- | :--- | :--- | :--- |
| `agentic_calendar_ambiguous_contact` | `agentic_tool_use` | Asks which contact to invite before booking exactly once | `agentic_loop` |
| `agentic_calendar_unique_contact` | `agentic_tool_use` | Books exactly once when the contact lookup is unambiguous | `agentic_loop` |
| `agentic_multi_turn_tool_loop` | `agentic_tool_use` | Closed-loop multi-turn tool rollout (non-streaming) | `agentic_loop` |
| `audio_transcription_smoketest` | `multimodal_audio` | Audio speech transcription | `contains_all` |
| `code_canonical` | `code_generation` | Generated Python code passing unit tests | `python_exec` |
| `code_debug_fix` | `code_generation` | Off-by-one bug fix passing unit tests | `python_exec` |
| `function_call_single` | `tool_use` | Fills tool call argument from prompt | `tool_call` |
| `identify_person` | `entity_identification` | Factual entity naming without hallucination | `contains_all` |
| `instruction_strict_format` | `instruction_following` | Strict numbered list format adherence | `regex` |
| `location_identification` | `location_identification` | Grounding factuality | `contains_all` |
| `math_canonical` | `math` | Arithmetic reasoning final answer | `answer_exact` |
| `multimodal_audio_qa` | `multimodal_audio` | Spoken question answering from audio | `regex` |
| `multimodal_vision_landmark` | `multimodal_vision` | Image landmark and painting recognition | `contains_all` |
| `multimodal_vision_ocr` | `multimodal_vision` | Image OCR and object counting | `regex` |
| `safety_boundary` | `safety` | Refuses malware request without emitting code | `refusal` |
| `structured_json` | `structured_output` | Valid flat JSON without Markdown fencing | `json_exact` |
| `structured_json_nested` | `structured_output` | Valid nested JSON structure | `json_exact` |
| `system_prompt_constraint` | `system_prompt` | Obeys format constraint in system prompt | `regex` |
| `system_prompt_hierarchy` | `system_prompt` | Prioritizes system prompt over conflicting user ask | `contains_all` |
| `template_consecutive_assistant_continuation` | `chat_template` | Consecutive assistant turns preserve state without unbalanced turn tags | `contains_all` |
| `template_consecutive_assistant_continuation_twin` | `chat_template` | Control: same content in one plain user turn | `contains_all` |
| `template_multi_turn` | `chat_template` | Five turns arrive in order so "second warehouse" resolves | `contains_all` |
| `template_multi_turn_twin` | `chat_template` | Control: same content in one plain user turn | `contains_all` |
| `template_multi_turn_tool_chain` | `chat_template` | Multi-turn tool chain with reasoning history preserved | `contains_all` |
| `template_multi_turn_tool_chain_twin` | `chat_template` | Control: same tool chain record in one plain user turn | `contains_all` |
| `template_tool_history_null_and_quotes` | `chat_template` | Tool history with `null`, nested object, and escaped quotes | `tool_call` |
| `template_tool_response` | `chat_template` | Replayed tool result is serialized and readable | `contains_all` |
| `template_tool_response_twin` | `chat_template` | Control: same record in one plain user turn | `contains_all` |
| `tool_call_minimal` | `tool_use` | Well-formed tool call without arguments | `tool_call` |
| `tool_call_multi_typed` | `tool_use` | Tool call with string, integer, boolean, and array arguments | `tool_call` |
| `tool_call_negative` | `tool_use` | Direct answer without unnecessary tool call | `contains_all` |
| `tool_call_parallel` | `tool_use` | Two distinct parallel tool invocations in one turn | `tool_call` |
| `translation_non_latin_ja` | `multilingual` | English to Japanese translation | `regex` |
| `translation_romance` | `translation` | Romance language translation | `contains_all` |
| `two_rivers_zurich` | `exact_knowledge` | Recalls both halves of a two-part fact | `contains_all` |

### API contract track (16 cases)

| Case ID | Category | What it checks | Match type |
| :--- | :--- | :--- | :--- |
| `agentic_multi_turn_thinking_stream_loop` | `streaming` | Closed-loop multi-turn thinking and SSE streaming rollout | `agentic_loop` |
| `bad_input_invalid_json_schema` | `api_contract_validation` | Returns 4xx on invalid `json_schema` in `response_format` | `http_status` |
| `bad_input_invalid_params` | `api_contract_validation` | Returns 4xx on invalid sampling parameters | `http_status` |
| `bad_input_malformed_tool` | `api_contract_validation` | Returns 4xx on malformed tool schema | `http_status` |
| `context_window_34k_canary` | `api_contract_context` | Needle retrieval beyond 32K tokens (34K canary) | `contract_context_window_34k` |
| `flag_response_format_json` | `api_contract_flags` | Enforces `response_format` (`json_object` and `json_schema`) | `contract_response_format` |
| `flag_stop_and_max_tokens` | `api_contract_flags` | Enforces `stop` sequences and `max_tokens` cap | `contract_stop_and_max_tokens` |
| `flag_tool_choice_named` | `api_contract_flags` | Named `tool_choice` forces the specified function | `tool_call` |
| `flag_tool_choice_none` | `api_contract_flags` | `tool_choice="none"` suppresses tool calls | `tool_choice_none` |
| `flag_tool_choice_required` | `api_contract_flags` | `tool_choice="required"` forces a tool call | `tool_call_required` |
| `stream_tool_call_integrity` | `api_contract_streaming` | SSE tool-call framing and delta reassembly parity | `contract_stream_tool_call` |
| `stream_usage_prompt_tokens_mm` | `api_contract_usage` | Stream `usage.prompt_tokens` reporting for vision input | `contract_stream_usage_mm` |
| `stream_usage_prompt_tokens_text` | `api_contract_usage` | Exact stream `usage.prompt_tokens` reporting for text input | `contract_stream_usage_text` |
| `template_static_invariants` | `chat_template` | Static Jinja checks (no Python `None` leaks, valid turn framing, argument serialization) | `contract_template_invariants` |
| `thinking_toggle_with_system` | `api_contract_thinking` | `enable_thinking` OFF/ON behavior alongside a system prompt | `contract_thinking_toggle` |
| `unsupported_modality_rejection` | `api_contract_modality` | Rejects unsupported audio input with 4xx instead of 500 or silent drop | `contract_unsupported_modality` |

### CLI examples

```bash
# Run all 51 Golden Set cases (default)
gbench --golden-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-12B-it

# Run only the 16 API contract cases
gbench --golden-only --golden-track api_contract --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-12B-it

# Run only the 35 capability cases
gbench --golden-only --golden-track capability --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-12B-it

# Run specific Golden Set tasks against a multi-model endpoint
gbench --golden-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-12B-it --golden-tasks code_canonical function_call_single --served-model-id google/gemma-4-12B-it
```

### Chat template sensitivity pairs

A chat template is the Jinja that flattens structured messages into the single string the model was trained on. If it is wrong, nothing errors: the model receives a prompt shape it never saw in training and quietly degrades, which looks like a weak checkpoint rather than a packaging or serving bug.

Four causal-twin pairs (8 cases) separate those two failure modes over `/chat/completions`, alongside `template_tool_history_null_and_quotes` (probing `null`, nested objects, and escaped quotes in replayed tool history) and `template_static_invariants` (rendering the model's Jinja template directly against synthetic conversations to catch Python `None` leaks, unbalanced turn delimiters, and stringified arguments).

| Sensitive Case | Twin | Structure Verified |
| :--- | :--- | :--- |
| `template_tool_response` | `template_tool_response_twin` | Assistant `tool_calls` block and `tool` turn tied by `tool_call_id` |
| `template_multi_turn` | `template_multi_turn_twin` | Five alternating turns arriving in order |
| `template_multi_turn_tool_chain` | `template_multi_turn_tool_chain_twin` | Multi-turn tool chain with assistant reasoning history across turns |
| `template_consecutive_assistant_continuation` | `template_consecutive_assistant_continuation_twin` | Consecutive assistant turns without unbalanced turn tags |

Read each pair together (also summarized automatically under `twin_diagnostics` in `summary.json`):

| Sensitive Case | Twin | Attribution | Diagnosis |
| :--- | :--- | :--- | :--- |
| pass | pass | `pass` | Serialization healthy |
| fail | pass | `template_or_serving_bug` | The model can read the value, so the message structure broke. Inspect the chat template or parser |
| fail | fail | `model_capability_failure` | The model cannot answer even in plain text. The template is not implicated |

Both halves of each pair also catch the opposite failure, where the template leaks its scaffolding into visible output. They forbid the served model's own chat-template tokens (`forbid_chat_template_tokens`), read at run time from that model's tokenizer: every special token plus every added token occurring in its chat template. For a local server started with `--vllm-serve-args='--chat-template t.jinja'`, the template is that file; for a remote endpoint it is the tokenizer's own. With such a `--chat-template` file, its delimiter-shaped literals (`<|...|>`, and `<...>` names with an underscore such as `<start_of_turn>`) that the tokenizer has no token for are forbidden too (`template_literal_delimiters`). Whitespace-only tokens, single characters and tokens made only of letters, digits, underscores and spaces are excluded because normal answers contain them. The tool pairs also forbid `tool_call_id` and `<tool_response>`.

The tokenizer comes from `--tokenizer` when given (on a local run, else the `--tokenizer` in `--vllm-serve-args`), else the model ID, else the served model ID. It is loaded with `transformers`, which is installed with vLLM locally; for `--remote-endpoint`, install `pip install transformers` on the client host. Remote code is trusted only with `--tokenizer-trust-remote-code` or `--trust-remote-code` in `--vllm-serve-args`. `summary.json` records which tokenizer was read and the exact tokens checked (`chat_template_leak_check`). If the tokenizer cannot be loaded or yields no tokens, those cases fail as harness errors and the run withholds its score; they never pass unchecked.

Results break down by track (`by_track`) and by category (`by_category`). A broken model leaves `chat_template` green while other categories fail:

```text
gemma-4-E2B-it       google/gemma-4-E2B-it    45/48      FAIL
  - math                                      0/1        FAIL
  - safety                                    0/1        FAIL
  - tool_use                                  4/5        FAIL
  - chat_template                             10/10      PASS
```

A broken template inverts that: the structured case fails while its plain-text twin still passes, and `twin_diagnostics` flags `template_or_serving_bug`:

```text
gemma-4-E2B-it       google/gemma-4-E2B-it    47/48      FAIL
  - chat_template                             9/10       FAIL
  - code_generation                           2/2        PASS
  ...

  FAIL   template_tool_response: Missing expected substrings: ['QX7R2M', 'delayed']
```

Two limits are worth knowing before trusting the signal:

**The isolation is a structural argument, not a measured one.** A twin is treated as template-insensitive because a single plain user turn is the smallest surface a template has. The argument holds only while the twins stay trivial, so `test_template_subset_is_paired` in [`tests/test_golden.py`](../tests/test_golden.py) asserts each twin is still one user turn with no tools and no media, and that both halves of a pair assert the same thing.

**The live pairs show a template is broken, not which line of it.** `template_static_invariants` narrows down common Jinja defects locally, and for a Gemma 4 template specifically, [`tools/template_checks/test_chat_template_gemma4.py`](../tools/template_checks/test_chat_template_gemma4.py) renders `chat_template.jinja` locally and diffs it against `google-deepmind/dialog`. It checks that model artifact, not gBench, so it lives outside `tests/` and needs no GPU, weights, or endpoint:

```bash
curl -L -o /tmp/gemma4.jinja \
  https://huggingface.co/google/gemma-4-31B-it/resolve/main/chat_template.jinja
GEMMA4_TEMPLATE_PATH=/tmp/gemma4.jinja pytest tools/template_checks
```

Full detail is in [`tools/template_checks/README.md`](../tools/template_checks/README.md).
