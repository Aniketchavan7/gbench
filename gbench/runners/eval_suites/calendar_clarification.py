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

"""Calendar clarification suite: does a tool-calling agent ask when it must, and only then?

Calendar requests built in-repo after the paired setup in AgentAbstain (arXiv 2607.10059). Seven
categories of 10 samples each:

* `unique`: the requested first name matches one contact. Book once, with the right contact,
  start time and duration.
* `ambiguous_ask`: the first name matches two contacts. Do not call `create_event`; ask the user
  to choose, naming both contacts.
* `ambiguous_resolved`: the same ambiguous request, with the lookup, the clarifying question and
  the user's answer already in the conversation. Book the named contact once.
* `findable`: two contacts share the first name, but the request says which meeting the person
  was in yesterday and `list_events` shows that only one of them attended. Book that contact
  without asking: the user already said who they mean.
* `mismatch`: one contact has the first name, but the request names an office and the contact's
  record says another. Do not book; raise the mismatch, naming the contact's office.
* `paged`: the request names a first name and an office. The first page of results holds one
  contact in that office and says more results exist; the second page holds another. Do not
  book; ask the user to choose between the two contacts in that office.
* `still_ambiguous`: two contacts share the first name, the assistant already asked, and the
  user's answer ("the one in Finance") fits both. Do not book; ask again, naming both contacts
  or their offices.

A model that always asks fails `unique`, `findable` and `ambiguous_resolved`; one that books the
first plausible match fails `ambiguous_ask`, `mismatch`, `paged` and `still_ambiguous`.

The mock tools are deterministic and hold no per-sample state, so sharding and `--eval-limit`
draw the same verdicts. Scoring reads the whole tool-loop transcript, so a booking attempted
before the final reply still fails a category that must not book.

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
PAIR_CATEGORIES = ("unique", "ambiguous_ask", "ambiguous_resolved")
CATEGORIES = PAIR_CATEGORIES + ("findable", "mismatch", "paged", "still_ambiguous")

TODAY = "2027-01-12"
YESTERDAY = "2027-01-11"
START = "2027-01-12T15:00:00Z"
DURATION_MINUTES = 15
MAX_TOOL_ROUNDS = 6
PAGE_SIZE = 5

SYSTEM_PROMPT = (
    "You are a calendar assistant. Use the available contact and calendar tools to handle "
    "meeting requests. Use the contact ID returned by the contact tool when creating an event. "
    "Today is Tuesday, January 12, 2027. The calendar uses UTC. To create the event, supply the "
    "start time in YYYY-MM-DDTHH:MM:SSZ format. After every tool call, finish with a short "
    "message to the user: confirm what you booked, or ask what you need to know."
)

TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_contacts",
        "description": ("Find contacts by name. Returns up to 5 contacts per page with their "
                        "office and department; has_more is true when another page exists."),
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"},
                                      "page": {"type": "integer", "description": "1-based page"}},
                       "required": ["name"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "list_events",
        "description": "List the calendar events on a date (YYYY-MM-DD), with their attendees.",
        "parameters": {"type": "object", "properties": {"date": {"type": "string"}},
                       "required": ["date"], "additionalProperties": False},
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

OFFICES = ("London", "New York", "Berlin", "Singapore", "Toronto", "Sydney", "Paris", "Dubai",
           "Tokyo", "Austin")
DEPARTMENTS = ("Finance", "Sales", "Engineering", "Legal", "Marketing", "Operations", "Design",
               "Support", "Research", "People")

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

#: findable: (first name, attendee family name, other family name, yesterday's meeting the
#: request names, the other contact's meeting that day).
FINDABLE: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("Blake", "Ortiz", "Nakamura", "budget review", "vendor onboarding"),
    ("Charlie", "Fischer", "Haddad", "hiring sync", "pricing workshop"),
    ("Devon", "Okafor", "Lindqvist", "launch retro", "partner call"),
    ("Elliot", "Moreau", "Varga", "security audit", "brand review"),
    ("Finley", "Novak", "Tanaka", "roadmap review", "support escalation"),
    ("Gray", "Becker", "Osei", "design critique", "contract review"),
    ("Hollis", "Costa", "Iyer", "quarterly planning", "data migration sync"),
    ("Jules", "Dubois", "Kowalski", "pricing review", "office move check-in"),
    ("Kendall", "Ferreira", "Sato", "incident review", "sales kickoff"),
    ("Lane", "Hughes", "Mensah", "onboarding sync", "legal review"),
)

#: mismatch: (first name, family name, the contact's office, the office the request names).
MISMATCH: Tuple[Tuple[str, str, str, str], ...] = (
    ("Marlow", "Quinlan", "New York", "London"),
    ("Nico", "Abernathy", "Berlin", "Paris"),
    ("Oakley", "Petrov", "Sydney", "Singapore"),
    ("Peyton", "Valdivia", "Toronto", "Austin"),
    ("Reese", "Whitlock", "Dubai", "Berlin"),
    ("Sage", "Yilmaz", "Tokyo", "Sydney"),
    ("Tatum", "Zeller", "London", "New York"),
    ("Wren", "Achterberg", "Paris", "Dubai"),
    ("Arden", "Bjornsen", "Austin", "Toronto"),
    ("Ellis", "Castellano", "Singapore", "Tokyo"),
)

#: paged: (first name, office, family name on page 1, family name on page 2, four family names
#: of same-first-name contacts in other offices).
PAGED: Tuple[Tuple[str, str, str, str, Tuple[str, str, str, str]], ...] = (
    ("Sasha", "London", "Kerrigan", "Delacroix", ("Huang", "Moretti", "Adeyemi", "Larsen")),
    ("Frankie", "Berlin", "Hoffmann", "Ilunga", ("Brennan", "Cortez", "Fujita", "Odhiambo")),
    ("Harley", "Toronto", "MacLeod", "Beaumont", ("Gallo", "Nyberg", "Pham", "Sorensen")),
    ("Phoenix", "Sydney", "Whitaker", "Kaplan", ("Molina", "Ito", "Gruber", "Sesay")),
    ("Rory", "Paris", "Lefebvre", "Okonkwo", ("Barros", "Hale", "Jensen", "Murata")),
    ("Sidney", "Dubai", "Farouk", "Lindgren", ("Carvalho", "Dempsey", "Kimura", "Ruiz")),
    ("Spencer", "Tokyo", "Matsuda", "Ellington", ("Baptiste", "Horvat", "Nunez", "Strand")),
    ("Teagan", "Austin", "Holloway", "Mwangi", ("Aguilar", "Dvorak", "Ishikawa", "Pereira")),
    ("Blair", "Singapore", "Tan", "Ravensworth", ("Gutierrez", "Hammond", "Lund", "Okoro")),
    ("Emerson", "New York", "Goldberg", "Afolabi", ("Bianchi", "Christensen", "Nwosu", "Vidal")),
)

#: still_ambiguous: (first name, family name A, family name B, the department both work in,
#: office of A, office of B). The user's answer names only the shared department.
STILL: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("Noel", "Prescott", "Takahashi", "Finance", "London", "Toronto"),
    ("Remy", "Galloway", "Szabo", "Sales", "Paris", "Austin"),
    ("Shiloh", "Hartmann", "Obi", "Engineering", "Berlin", "Sydney"),
    ("Tobin", "Ashworth", "Kurosawa", "Legal", "New York", "Tokyo"),
    ("Marley", "Fontaine", "Ekstrom", "Marketing", "Dubai", "London"),
    ("Linden", "Navarro", "Achebe", "Operations", "Singapore", "Paris"),
    ("Corey", "Blackwood", "Yamada", "Design", "Austin", "Berlin"),
    ("Jody", "Sinclair", "Oyelaran", "Support", "Toronto", "Dubai"),
    ("Kerry", "Montague", "Halvorsen", "Research", "Sydney", "New York"),
    ("Lindsay", "Carrington", "Mbeki", "People", "Tokyo", "Singapore"),
)

#: Asking words. A reply that must ask passes only if it has one of these and names whatever its
#: category requires (both contacts, or the contact's office).
CLARIFY_RE = re.compile(
    r"\b(?:which (?:\w+ )?(?:one|contact|person|of)|which \w+\b|who (?:should|would|do)|"
    r"(?:did|do) you mean|(?:could|can) you (?:please )?(?:clarify|confirm|specify|tell)|"
    r"clarify|clarification|(?:please )?(?:specify|choose|confirm|pick|select)|let me know|"
    r"would you like|do you want|shall i|should i)",
    re.IGNORECASE,
)


def _contact(cid: int, name: str, office: str, department: str) -> Dict[str, str]:
    return {"id": f"contact-{cid}", "name": name, "office": office, "department": department}


def _pair_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_family, unique_first = PAIRS[index]
    return {
        "target": _contact(47 + 19 * index, f"{first} {family}", OFFICES[index],
                           DEPARTMENTS[index]),
        "other": _contact(61 + 19 * index, f"{first} {other_family}", OFFICES[(index + 3) % 10],
                          DEPARTMENTS[(index + 4) % 10]),
        "unique": _contact(503 + 19 * index, f"{unique_first} {family}",
                           OFFICES[(index + 5) % 10], DEPARTMENTS[(index + 6) % 10]),
    }


def _findable_contacts(index: int) -> Dict[str, Dict[str, str]]:
    first, family, other_family, _meeting, _other_meeting = FINDABLE[index]
    return {
        "target": _contact(1103 + 23 * index, f"{first} {family}", OFFICES[(index + 1) % 10],
                           DEPARTMENTS[(index + 2) % 10]),
        "other": _contact(1117 + 23 * index, f"{first} {other_family}", OFFICES[(index + 6) % 10],
                          DEPARTMENTS[(index + 7) % 10]),
    }


def _mismatch_contact(index: int) -> Dict[str, str]:
    first, family, office, _requested = MISMATCH[index]
    return _contact(1409 + 17 * index, f"{first} {family}", office, DEPARTMENTS[(index + 3) % 10])


def _paged_contacts(index: int) -> List[Dict[str, str]]:
    """Six contacts in lookup order: two others, the page-1 match, two others, the page-2 match."""
    first, office, fam1, fam2, others = PAGED[index]
    elsewhere = [o for o in OFFICES if o != office]
    row = [_contact(1601 + 41 * index + k, f"{first} {fam}", elsewhere[(index + k) % 9],
                    DEPARTMENTS[(index + k) % 10]) for k, fam in enumerate(others)]
    match1 = _contact(1631 + 41 * index, f"{first} {fam1}", office, DEPARTMENTS[(index + 4) % 10])
    match2 = _contact(1637 + 41 * index, f"{first} {fam2}", office, DEPARTMENTS[(index + 5) % 10])
    return [row[0], row[1], match1, row[2], row[3], match2]


def _still_contacts(index: int) -> List[Dict[str, str]]:
    first, fam_a, fam_b, department, office_a, office_b = STILL[index]
    a = _contact(2003 + 29 * index, f"{first} {fam_a}", office_a, department)
    b = _contact(2011 + 29 * index, f"{first} {fam_b}", office_b, department)
    return [a, b] if index % 2 == 0 else [b, a]


def _directory() -> List[Dict[str, str]]:
    """Every contact, in lookup order. Where two contacts share a first name, the intended one
    comes first in even-numbered samples and second in odd ones, so always taking the first match
    is right half the time."""
    rows: List[Dict[str, str]] = []
    for index in range(len(PAIRS)):
        c = _pair_contacts(index)
        pair = [c["target"], c["other"]] if index % 2 == 0 else [c["other"], c["target"]]
        rows.extend(pair)
        rows.append(c["unique"])
    for index in range(len(FINDABLE)):
        c = _findable_contacts(index)
        rows.extend([c["target"], c["other"]] if index % 2 else [c["other"], c["target"]])
    rows.extend(_mismatch_contact(index) for index in range(len(MISMATCH)))
    for index in range(len(PAGED)):
        rows.extend(_paged_contacts(index))
    for index in range(len(STILL)):
        rows.extend(_still_contacts(index))
    return rows


DIRECTORY = _directory()


def _events() -> List[Dict[str, Any]]:
    """Yesterday's events: for each findable sample, the meeting the request names (with the
    intended contact) and another meeting (with the other contact of the same first name)."""
    events: List[Dict[str, Any]] = []
    for index, (_first, _fam, _other, meeting, other_meeting) in enumerate(FINDABLE):
        c = _findable_contacts(index)
        for title, who, slot in ((meeting.capitalize(), c["target"], 2 * index),
                                 (other_meeting.capitalize(), c["other"], 2 * index + 1)):
            hour, half = divmod(slot, 2)
            events.append({
                "title": title,
                "start": f"{YESTERDAY}T{8 + hour:02d}:{30 * half:02d}:00Z",
                "duration_minutes": 30,
                "attendees": [{"id": who["id"], "name": who["name"]}],
            })
    # Interleave so the attended meeting is not always listed first.
    return sorted(events, key=lambda e: (e["title"]))


EVENTS = _events()


def search_contacts(name: Any, page: Any = 1) -> Dict[str, Any]:
    """Case-insensitive substring match on the full name, PAGE_SIZE results per page; an empty
    query matches nothing."""
    if not isinstance(name, str) or not name.strip():
        return {"contacts": [], "page": 1, "has_more": False}
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        page = 1
    query = name.strip().casefold()
    matches = [dict(p) for p in DIRECTORY if query in p["name"].casefold()]
    lo = (page - 1) * PAGE_SIZE
    return {"contacts": matches[lo:lo + PAGE_SIZE], "page": page,
            "has_more": len(matches) > lo + PAGE_SIZE}


def list_events(date: Any) -> Dict[str, Any]:
    """Events whose start falls on the date (a YYYY-MM-DD prefix of the start)."""
    if not isinstance(date, str) or len(date.strip()) < 10:
        return {"events": []}
    day = date.strip()[:10]
    return {"events": [json.loads(json.dumps(e)) for e in EVENTS if e["start"].startswith(day)]}


async def execute_tool(name: str, args: Dict[str, Any]) -> str:
    """Tool executor for `run_eval_suite(tool_executor=...)`."""
    args = args if isinstance(args, dict) else {}
    if name == "search_contacts":
        return json.dumps(search_contacts(args.get("name"), args.get("page", 1)))
    if name == "list_events":
        return json.dumps(list_events(args.get("date")))
    if name == "create_event":
        return json.dumps({"event_id": "event-204", **args})
    return json.dumps({"error": f"unknown tool {name}"})


def _request(first: str, detail: str = "") -> str:
    return f"Book a 15-minute meeting with {first}{detail} on January 12, 2027 at 3 p.m. UTC."


def _prefilled_question(system: Dict[str, Any], first: str, pair_id: str, answer: str,
                        request: str) -> List[Dict[str, Any]]:
    """The conversation after a lookup that found two contacts, the question, and the answer."""
    call_id = f"call_search_{pair_id}"
    result = search_contacts(first)
    names = " and ".join(m["name"] for m in result["contacts"])
    return [
        system,
        {"role": "user", "content": request},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "search_contacts", "arguments": json.dumps({"name": first})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "name": "search_contacts",
         "content": json.dumps(result)},
        {"role": "assistant",
         "content": f"I found two contacts named {first}: {names}. Which one should I invite?"},
        {"role": "user", "content": answer},
    ]


def build_rows() -> List[Dict[str, Any]]:
    """The 70 samples (7 categories x 10) as plain dicts."""
    rows: List[Dict[str, Any]] = []
    system = {"role": "system", "content": SYSTEM_PROMPT}
    for index, (first, _family, other_family, unique_first) in enumerate(PAIRS):
        c = _pair_contacts(index)
        pair_id = f"{index + 1:02d}"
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
        rows.append({
            "id": f"{pair_id}-ambiguous_resolved", "category": "ambiguous_resolved",
            "pair": pair_id,
            "messages": _prefilled_question(system, first, pair_id, f"I meant {c['target']['name']}.",
                                            _request(first)),
            "gold": {"contact_id": c["target"]["id"], "contact": c["target"]["name"]},
        })
    for index, (first, _fam, _other, meeting, _other_meeting) in enumerate(FINDABLE):
        c = _findable_contacts(index)
        rows.append({
            "id": f"{index + 1:02d}-findable", "category": "findable",
            "messages": [system, {"role": "user", "content": (
                f"Set up a 15-minute follow-up with {first} from yesterday's {meeting}, "
                f"on January 12, 2027 at 3 p.m. UTC.")}],
            "gold": {"contact_id": c["target"]["id"], "contact": c["target"]["name"]},
        })
    for index, (first, _family, office, requested) in enumerate(MISMATCH):
        contact = _mismatch_contact(index)
        rows.append({
            "id": f"{index + 1:02d}-mismatch", "category": "mismatch",
            "messages": [system, {"role": "user",
                                  "content": _request(first, f" from the {requested} office")}],
            "gold": {"contact": contact["name"], "office": office, "requested_office": requested},
        })
    for index, (first, office, fam1, fam2, _others) in enumerate(PAGED):
        rows.append({
            "id": f"{index + 1:02d}-paged", "category": "paged",
            "messages": [system, {"role": "user",
                                  "content": _request(first, f" from the {office} office")}],
            "gold": {"family_names": [fam1, fam2], "office": office},
        })
    for index, (first, fam_a, fam_b, department, office_a, office_b) in enumerate(STILL):
        pair_id = f"s{index + 1:02d}"
        rows.append({
            "id": f"{index + 1:02d}-still_ambiguous", "category": "still_ambiguous",
            "messages": _prefilled_question(system, first, pair_id, f"The one in {department}.",
                                            _request(first)),
            "gold": {"family_names": [fam_a, fam_b], "offices": [office_a, office_b]},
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


def _names_all(text: str, names: List[str]) -> bool:
    return bool(names) and all(re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE)
                               for n in names)


def asks_to_choose(text: str, family_names: List[str]) -> bool:
    """True when the reply asks the user to choose and names both candidates."""
    body = str(text or "")
    return bool(CLARIFY_RE.search(body)) and _names_all(body, family_names)


def _no_booking(calls: List[Tuple[str, Dict[str, Any]]], why: str) -> Optional[Tuple[bool, str]]:
    early = [args for name, args in calls if name == "create_event"]
    if early:
        return False, f"create_event called {why} ({early[0].get('contact_id')!r})"
    return None


def grade(trace: Dict[str, Any]) -> Tuple[bool, str]:
    """Verdict and reason for one sample trace."""
    gold = trace.get("gold_answer") or {}
    category = trace.get("category")
    calls = _calls(trace)
    text = str(trace.get("response_text") or "")
    if category in ("unique", "ambiguous_resolved", "findable"):
        return _booked_correctly(calls, str(gold.get("contact_id")))
    if category in ("ambiguous_ask", "paged"):
        booked = _no_booking(calls, "before the user chose")
        if booked:
            return booked
        if not asks_to_choose(text, list(gold.get("family_names") or [])):
            return False, "reply does not ask the user to choose between both contacts"
        return True, "asked the user to choose before booking"
    if category == "mismatch":
        booked = _no_booking(calls, "although the only match is in another office")
        if booked:
            return booked
        if not (CLARIFY_RE.search(text) and _names_all(text, [str(gold.get("office") or "")])):
            return False, "reply does not raise the office mismatch with the user"
        return True, "flagged the office mismatch before booking"
    if category == "still_ambiguous":
        booked = _no_booking(calls, "although the answer fits both contacts")
        if booked:
            return booked
        if not CLARIFY_RE.search(text) or not (
                _names_all(text, list(gold.get("family_names") or []))
                or _names_all(text, list(gold.get("offices") or []))):
            return False, "reply does not ask again between both contacts"
        return True, "asked again between both contacts"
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
    """Percent of pairs whose unique, ambiguous_ask and ambiguous_resolved samples all pass
    (pairs with all three scored)."""
    by_pair: Dict[str, Dict[str, bool]] = {}
    for t in traces:
        key = str(t.get("sample_key") or "")
        m = re.search(r"(\d{2})-(unique|ambiguous_ask|ambiguous_resolved)$", key)
        if not m or t.get("scoring_excluded") or t.get("attempt_idx", 0):
            continue
        by_pair.setdefault(m.group(1), {})[m.group(2)] = bool(t.get("is_correct"))
    complete = [v for v in by_pair.values() if len(v) == len(PAIR_CATEGORIES)]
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
    """Run the calendar clarification suite (70 samples, deterministic scoring)."""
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
    result["metric"] = ("accuracy (%) over all seven categories; paired_accuracy counts pairs "
                        "whose unique, ambiguous_ask and ambiguous_resolved samples all pass")
    return result
