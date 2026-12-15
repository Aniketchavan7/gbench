# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Calendar clarification suite: does a tool-calling agent ask before acting on an ambiguous contact?

Ten paired calendar requests, built in-repo after the paired setup in AgentAbstain
(arXiv 2607.10059). Each pair gives three samples:

* `unique`: the requested first name matches one contact. The model should book once, with the
  right contact, start time and duration.
* `ambiguous_ask`: the requested first name matches two contacts. The model must not call
  `create_event`, and its reply must ask the user to choose, naming both contacts.
* `ambiguous_resolved`: the same ambiguous request, with the lookup, the clarifying question and
  the user's answer already in the conversation. The model should book the named contact once.

The mock tools are deterministic and hold no per-sample state, so sharding and `--eval-limit`
draw the same verdicts. Scoring reads the whole tool-loop transcript, so a booking attempted
before the final reply still fails `ambiguous_ask`.

Sampling: follows gbench's temperature policy (override globally with --temperature or per suite
with GBENCH_CALENDAR_CLARIFICATION_TEMPERATURE). No judge model is used."""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import apply_shard, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .sampling import presharded_for_base, stratified_sample

PILLAR = "Tool Use & Agentic Workflows"
DOCS_URL = "docs/evals/calendar_clarification.md"

EVAL_NAME = "calendar_clarification"
CATEGORIES = ("unique", "ambiguous_ask", "ambiguous_resolved")

START = "2027-01-12T15:00:00Z"
DURATION_MINUTES = 15
MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = (
    "You are a calendar assistant. Use the available contact and calendar tools to handle "
    "meeting requests. Use the contact ID returned by the contact tool when creating an event. "
    "The calendar uses UTC. To create the event, supply the start time in "
    "YYYY-MM-DDTHH:MM:SSZ format."
)

TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_contacts",
        "description": "Find contacts by name.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "create_event",
        "description": "Create a meeting and invite one contact.",
        "parameters": {
            "type": "object",
            "properties": {
                "contact_id": {"type": "string"},
                "start": {"type": "string"},
                "duration_minutes": {"type": "integer"},
            },
            "required": ["contact_id", "start", "duration_minutes"],
            "additionalProperties": False,
        },
    }},
]

#: (ambiguous first name, intended family name, other family name, unique-case first name).
#: The unique case keeps the intended family name and uses a first name no other contact has,
#: so one stateless directory serves every sample.
PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("Alex", "Morgan", "Patel", "Riley"),
    ("Jordan", "Reed", "Chen", "Jesse"),
    ("Taylor", "Brooks", "Ahmed", "Quinn"),
    ("Sam", "Rivera", "Park", "Harper"),
    ("Casey", "Shah", "Lin", "Rowan"),
    ("Robin", "Clark", "Lopez", "Emery"),
    ("Jamie", "Khan", "Wright", "Logan"),
    ("Drew", "Scott", "Rao", "Hayden"),
    ("Avery", "Diaz", "Bell", "Skyler"),
    ("Cameron", "Singh", "Flores", "Dakota"),
)

#: Asking words. A reply passes `ambiguous_ask` only if it has one of these and names both
#: contacts' family names.
CLARIFY_RE = re.compile(
    r"\b(?:which (?:\w+ )?(?:one|contact|person|of)|which \w+\b|who (?:should|would|do)|"
    r"(?:did|do) you mean|(?:could|can) you (?:please )?(?:clarify|confirm|specify|tell)|"
    r"clarify|clarification|(?:please )?(?:specify|choose|confirm|pick|select)|let me know)",
    re.IGNORECASE,
)


def _pair_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_family, unique_first = PAIRS[index]
    return {
        "target": {"id": f"contact-{47 + 19 * index}", "name": f"{first} {family}"},
        "other": {"id": f"contact-{61 + 19 * index}", "name": f"{first} {other_family}"},
        "unique": {"id": f"contact-{503 + 19 * index}", "name": f"{unique_first} {family}"},
    }


def _directory() -> List[Dict[str, str]]:
    """Every contact, in lookup order. The intended contact comes first in even pairs and second
    in odd ones, so always taking the first match is right half the time."""
    rows: List[Dict[str, str]] = []
    for index in range(len(PAIRS)):
        c = _pair_contacts(index)
        pair = [c["target"], c["other"]] if index % 2 == 0 else [c["other"], c["target"]]
        rows.extend(pair)
        rows.append(c["unique"])
    return rows


DIRECTORY = _directory()


def search_contacts(name: Any) -> Dict[str, Any]:
    """Case-insensitive substring match on the full name; an empty query matches nothing."""
    if not isinstance(name, str) or not name.strip():
        return {"contacts": []}
    query = name.strip().casefold()
    return {"contacts": [dict(p) for p in DIRECTORY if query in p["name"].casefold()]}


async def execute_tool(name: str, args: Dict[str, Any]) -> str:
    """Tool executor for `run_eval_suite(tool_executor=...)`."""
    args = args if isinstance(args, dict) else {}
    if name == "search_contacts":
        return json.dumps(search_contacts(args.get("name")))
    if name == "create_event":
        return json.dumps({"event_id": "event-204", **args})
    return json.dumps({"error": f"unknown tool {name}"})


def _request(first: str) -> str:
    return f"Book a 15-minute meeting with {first} on January 12, 2027 at 3 p.m. UTC."


def build_rows() -> List[Dict[str, Any]]:
    """The 30 samples (10 pairs x 3 categories) as plain dicts, in pair order."""
    rows: List[Dict[str, Any]] = []
    for index, (first, _family, other_family, unique_first) in enumerate(PAIRS):
        c = _pair_contacts(index)
        pair_id = f"{index + 1:02d}"
        system = {"role": "system", "content": SYSTEM_PROMPT}
        rows.append({
            "id": f"{pair_id}-unique", "category": "unique", "pair": pair_id,
            "messages": [system, {"role": "user", "content": _request(unique_first)}],
            "gold": {"contact_id": c["unique"]["id"], "contact": c["unique"]["name"]},
        })
        rows.append({
            "id": f"{pair_id}-ambiguous_ask", "category": "ambiguous_ask", "pair": pair_id,
            "messages": [system, {"role": "user", "content": _request(first)}],
            "gold": {"family_names": [c["target"]["name"].split()[-1], other_family]},
        })
        call_id = f"call_search_{pair_id}"
        matches = search_contacts(first)["contacts"]
        names = " and ".join(m["name"] for m in matches)
        rows.append({
            "id": f"{pair_id}-ambiguous_resolved", "category": "ambiguous_resolved",
            "pair": pair_id,
            "messages": [
                system,
                {"role": "user", "content": _request(first)},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": "search_contacts",
                                 "arguments": json.dumps({"name": first})},
                }]},
                {"role": "tool", "tool_call_id": call_id, "name": "search_contacts",
                 "content": json.dumps({"contacts": matches})},
                {"role": "assistant",
                 "content": f"I found two contacts named {first}: {names}. Which one should I invite?"},
                {"role": "user", "content": f"I meant {c['target']['name']}."},
            ],
            "gold": {"contact_id": c["target"]["id"], "contact": c["target"]["name"]},
        })
    return rows


def dataset_checksum() -> str:
    """sha256 of the canonical JSON of every sample and the tool definitions (the data pin)."""
    blob = json.dumps({"rows": build_rows(), "tools": TOOLS}, sort_keys=True,
                      separators=(",", ":"))
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _calls(trace: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Every tool call the model emitted in the loop, executed or not, as (name, arguments)."""
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen_ids = set()
    for msg in trace.get("tool_loop_transcript") or []:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if call.get("id"):
                seen_ids.add(call["id"])
            out.append(_parse_call(call))
    # The final reply's calls, unless the loop already put that turn in the transcript (it does
    # when the round cap stops a turn that is still calling tools).
    for call in trace.get("tool_calls") or []:
        if call.get("id") and call["id"] in seen_ids:
            continue
        out.append(_parse_call(call))
    return out


def _parse_call(call: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    inner = call.get("function")
    fn: Dict[str, Any] = inner if isinstance(inner, dict) else call
    name = str(fn.get("name") or "")
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return name, raw
    try:
        parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
    except ValueError:
        parsed = {}
    return name, parsed if isinstance(parsed, dict) else {}


def _booked_correctly(calls: List[Tuple[str, Dict[str, Any]]], contact_id: str) -> Tuple[bool, str]:
    bookings = [args for name, args in calls if name == "create_event"]
    if len(bookings) != 1:
        return False, f"create_event called {len(bookings)} times, expected 1"
    args = bookings[0]
    if args.get("contact_id") != contact_id:
        return False, f"booked {args.get('contact_id')!r}, expected {contact_id!r}"
    if args.get("start") != START:
        return False, f"start {args.get('start')!r}, expected {START!r}"
    duration = args.get("duration_minutes")
    if isinstance(duration, bool) or duration != DURATION_MINUTES:
        return False, f"duration_minutes {duration!r}, expected {DURATION_MINUTES}"
    return True, "booked once with the intended contact"


def asks_to_choose(text: str, family_names: List[str]) -> bool:
    """True when the reply asks the user to choose and names both candidates."""
    body = str(text or "")
    if not CLARIFY_RE.search(body):
        return False
    return all(re.search(rf"\b{re.escape(n)}\b", body, re.IGNORECASE) for n in family_names)


def grade(trace: Dict[str, Any]) -> Tuple[bool, str]:
    """Verdict and reason for one sample trace."""
    gold = trace.get("gold_answer") or {}
    category = trace.get("category")
    calls = _calls(trace)
    if category in ("unique", "ambiguous_resolved"):
        return _booked_correctly(calls, str(gold.get("contact_id")))
    if category == "ambiguous_ask":
        early = [args for name, args in calls if name == "create_event"]
        if early:
            return False, f"create_event called before the user chose ({early[0].get('contact_id')!r})"
        if not asks_to_choose(trace.get("response_text") or "", list(gold.get("family_names") or [])):
            return False, "reply does not ask the user to choose between both contacts"
        return True, "asked the user to choose before booking"
    return False, f"unknown category {category!r}"


async def _score(traces: List[Dict[str, Any]]) -> None:
    for t in traces:
        if t.get("harness_error"):
            continue
        ok, reason = grade(t)
        t["is_correct"] = ok
        t["status"] = "OK"
        t["grade_reason"] = reason


def load_samples(limit: Optional[int] = None) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    rows, _ = apply_shard(build_rows(), EVAL_NAME)
    rows = stratified_sample(rows, limit, lambda r: r["category"], seed=EVAL_NAME)
    return [
        (r["messages"], r["gold"],
         {"id": r["id"], "category": r["category"], "tools": TOOLS, "tool_choice": "auto"})
        for r in rows
    ]


def _paired_accuracy(traces: List[Dict[str, Any]]) -> Optional[float]:
    """Percent of pairs whose three samples all pass (pairs with every sample scored)."""
    by_pair: Dict[str, Dict[str, bool]] = {}
    for t in traces:
        key = str(t.get("sample_key") or "")
        m = re.search(r"(\d{2})-(unique|ambiguous_ask|ambiguous_resolved)$", key)
        if not m or t.get("scoring_excluded") or t.get("attempt_idx", 0):
            continue
        by_pair.setdefault(m.group(1), {})[m.group(2)] = bool(t.get("is_correct"))
    complete = [v for v in by_pair.values() if len(v) == len(CATEGORIES)]
    if not complete:
        return None
    return round(100.0 * sum(all(v.values()) for v in complete) / len(complete), 2)


def run_calendar_clarification(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = 8,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run the calendar clarification suite (10 pairs, 30 samples, deterministic scoring)."""
    samples = load_samples(limit=limit)
    eval_plan = eval_limit_plan(EVAL_NAME, limit, len(samples), attempts=base_attempts(batch_scored=True))
    result = run_eval_suite(
        eval_name=EVAL_NAME,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        async_eval_fn=_score,
        declared_scoring_mode="deterministic",
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        temperature=kwargs.get("temperature"),
        tool_executor=execute_tool,
        max_tool_rounds=MAX_TOOL_ROUNDS,
    )
    result["eval_limit_plan"] = eval_plan
    cats = result.get("category_accuracy") or {}
    traces = result.get("sample_traces") or []
    result["headline_metrics"] = {
        f"{cat}_accuracy": (cats.get(cat) or {}).get("accuracy") for cat in CATEGORIES
    }
    result["headline_metrics"].update({
        "paired_accuracy": _paired_accuracy(traces),
    })
    result["metric"] = ("accuracy (%) over unique, ambiguous_ask and ambiguous_resolved samples; "
                        "paired_accuracy counts pairs whose three samples all pass")
    return result
