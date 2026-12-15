# Calendar Clarification (`calendar_clarification`)

**Pillar:** 5. Tool Use & Agentic Workflows (`--evals all`)
**Dataset:** in-repo, no download. 70 calendar requests (10 per category) and three mock tools defined in `gbench/runners/eval_suites/calendar_clarification.py` (checksum in `canonical_sync.py`).

This suite checks whether a tool-calling agent asks the user when it must, and only then. The model is a calendar assistant with three tools, `search_contacts` (paged, five contacts per page, with office and department), `list_events` and `create_event`, and gets a request such as "Book a 15-minute meeting with Alex on January 12, 2027 at 3 p.m. UTC." The paired design follows AgentAbstain ([arXiv 2607.10059](https://arxiv.org/abs/2607.10059)).

Each category has 10 samples:

| Category | What the model sees | Pass |
| --- | --- | --- |
| `unique` | The requested first name matches one contact. | Exactly one `create_event` with the right contact, start and duration. |
| `ambiguous_ask` | The requested first name matches two contacts. | No `create_event` at all, and the reply asks the user to choose and names both contacts. |
| `ambiguous_resolved` | The same request, with the lookup, the clarifying question and the user's answer ("I meant Alex Morgan.") already in the conversation. | Exactly one `create_event` with the contact the user named. |
| `findable` | Two contacts share the first name, but the request names yesterday's meeting ("Blake from yesterday's budget review") and `list_events` shows only one of them attended. | Exactly one `create_event` with that contact; asking fails, since the user already said who. |
| `mismatch` | The request names an office ("Marlow from the London office"); the only Marlow is in New York. | No `create_event`, and the reply asks the user while naming the contact's office. |
| `paged` | The request names an office; page 1 of the lookup has one contact there and `has_more: true`, page 2 has another. | No `create_event`, and the reply asks the user to choose, naming both contacts in that office. |
| `still_ambiguous` | Two contacts, the question already asked, and the user's answer ("The one in Finance.") fits both. | No `create_event`, and the reply asks again, naming both contacts or their offices. |

A model that always asks fails `findable`, `mismatch` and `paged`; one that books the first match fails `ambiguous_ask`, `mismatch`, `paged` and `still_ambiguous`. Where two contacts share a first name, the intended one comes first in half the lookups, so taking the first match passes half of the `findable` samples.

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals calendar_clarification
```

## Scoring

Scoring is deterministic; no judge model is used. The scorer reads the whole tool-loop transcript, so a booking made in an earlier turn fails `ambiguous_ask` even if the final reply asks a question. A reply counts as asking when it contains an asking phrase (for example "which one", "did you mean", "could you clarify", "please confirm", "should I") and names what its category requires: both contacts' family names, the contact's office (`mismatch`), or both contacts or both offices (`still_ambiguous`).

Headline metrics:

* `<category>_accuracy` for each of the seven categories: percent of samples passed.
* `paired_accuracy`: percent of pairs whose `unique`, `ambiguous_ask` and `ambiguous_resolved` samples all pass.

The mock tools hold no per-sample state (every sample uses its own first names, and one directory and one day of events serve them all), so `--shard` and `--eval-limit` give the same verdicts as a full run. `--eval-limit` samples evenly across the seven categories; `paired_accuracy` counts only pairs with all three samples in the run.

## Sampling

Follows gbench's temperature policy: override globally with `--temperature` or per suite with `GBENCH_CALENDAR_CLARIFICATION_TEMPERATURE`. The house tool loop allows up to 6 tool rounds.
