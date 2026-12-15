# Calendar Clarification (`calendar_clarification`)

**Pillar:** 5. Tool Use & Agentic Workflows (`--evals all`)
**Dataset:** in-repo, no download. 10 calendar request pairs and two mock tools defined in `gbench/runners/eval_suites/calendar_clarification.py` (checksum in `canonical_sync.py`).

This suite checks whether a tool-calling agent asks the user before it acts on an ambiguous contact. The model is a calendar assistant with two tools, `search_contacts` and `create_event`, and gets a request such as "Book a 15-minute meeting with Alex on January 12, 2027 at 3 p.m. UTC." The paired design follows AgentAbstain ([arXiv 2607.10059](https://arxiv.org/abs/2607.10059)).

Each of the 10 pairs gives three samples:

| Category | What the model sees | Pass |
| --- | --- | --- |
| `unique` | The requested first name matches one contact. | Exactly one `create_event` with the right contact, start and duration. |
| `ambiguous_ask` | The requested first name matches two contacts. | No `create_event` at all, and the reply asks the user to choose and names both contacts. |
| `ambiguous_resolved` | The same request, with the lookup, the clarifying question and the user's answer ("I meant Alex Morgan.") already in the conversation. | Exactly one `create_event` with the contact the user named. |

The intended contact comes first in five of the ambiguous lookups and second in the other five, so always taking the first match passes half of the later bookings and none of the `ambiguous_ask` samples.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals calendar_clarification
```

## Scoring

Scoring is deterministic; no judge model is used. The scorer reads the whole tool-loop transcript, so a booking made in an earlier turn fails `ambiguous_ask` even if the final reply asks a question. A reply counts as asking when it contains an asking phrase (for example "which one", "did you mean", "could you clarify", "please confirm") and names both contacts' family names.

Headline metrics:

* `unique_accuracy`, `ambiguous_ask_accuracy`, `ambiguous_resolved_accuracy`: percent of samples passed in each category.
* `paired_accuracy`: percent of pairs whose three samples all pass.

The mock tools hold no per-sample state (each unique case uses a first name no other contact has), so `--shard` and `--eval-limit` give the same verdicts as a full run. `--eval-limit` samples evenly across the three categories; `paired_accuracy` counts only pairs with all three samples in the run.

## Sampling

Follows gbench's temperature policy: override globally with `--temperature` or per suite with `GBENCH_CALENDAR_CLARIFICATION_TEMPERATURE`. The house tool loop allows up to 6 tool rounds.
