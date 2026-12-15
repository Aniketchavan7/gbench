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

"""calendar_clarification: data, mock tools, grading and a full run over a fake endpoint."""

import json
import re
from unittest import mock

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import calendar_clarification as cc


# --------------------------------------------------------------------------- #
# data and mock tools
# --------------------------------------------------------------------------- #
def test_seventy_samples_ten_per_category_with_unique_ids():
    rows = cc.build_rows()
    assert len(rows) == 70
    assert {c: sum(r["category"] == c for r in rows) for c in cc.CATEGORIES} == {
        c: 10 for c in cc.CATEGORIES}
    assert len({r["id"] for r in rows}) == 70


def test_directory_ids_are_unique_and_names_do_not_collide():
    ids = [p["id"] for p in cc.DIRECTORY]
    assert len(ids) == len(set(ids)) == 140
    assert len({p["name"] for p in cc.DIRECTORY}) == 140
    for first, family, other, unique_first in cc.PAIRS:
        assert len(cc.search_contacts(first)["contacts"]) == 2
        assert len(cc.search_contacts(unique_first)["contacts"]) == 1
        assert len(cc.search_contacts(f"{first} {family}")["contacts"]) == 1
        assert len(cc.search_contacts(f"{first} {other}")["contacts"]) == 1


def test_intended_contact_comes_first_in_half_the_ambiguous_lookups():
    firsts = []
    for index, (first, family, _other, _u) in enumerate(cc.PAIRS):
        firsts.append(cc.search_contacts(first)["contacts"][0]["name"] == f"{first} {family}")
    assert sum(firsts) == 5


def test_findable_meeting_names_exactly_one_of_the_two_contacts():
    events = cc.list_events(cc.YESTERDAY)["events"]
    assert len(events) == 20 and cc.list_events(cc.TODAY)["events"] == []
    for first, family, other, meeting, _other_meeting in cc.FINDABLE:
        assert len(cc.search_contacts(first)["contacts"]) == 2
        hits = [e for e in events if e["title"].lower() == meeting]
        assert [a["name"] for e in hits for a in e["attendees"]] == [f"{first} {family}"]
        assert any(a["name"] == f"{first} {other}" for e in events for a in e["attendees"])


def test_mismatch_has_one_contact_in_another_office():
    for first, family, office, requested in cc.MISMATCH:
        contacts = cc.search_contacts(first)["contacts"]
        assert [(c["name"], c["office"]) for c in contacts] == [(f"{first} {family}", office)]
        assert office != requested


def test_paged_second_office_match_is_only_on_page_two():
    for first, office, fam1, fam2, _others in cc.PAGED:
        p1, p2 = cc.search_contacts(first), cc.search_contacts(first, 2)
        assert p1["has_more"] is True and len(p1["contacts"]) == cc.PAGE_SIZE
        assert [c["name"] for c in p1["contacts"] if c["office"] == office] == [f"{first} {fam1}"]
        assert [(c["name"], c["office"]) for c in p2["contacts"]] == [(f"{first} {fam2}", office)]
        assert p2["has_more"] is False
    assert cc.search_contacts("Sasha", "2")["page"] == 1    # a non-integer page means page 1


def test_still_ambiguous_answer_fits_both_contacts():
    for first, _a, _b, department, office_a, office_b in cc.STILL:
        contacts = cc.search_contacts(first)["contacts"]
        assert {c["department"] for c in contacts} == {department}
        assert {c["office"] for c in contacts} == {office_a, office_b}


def test_canonical_sync_checksum_matches_the_data():
    from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC
    pinned = CANONICAL_SYNC["calendar_clarification"]["checksum"].split()[0]
    assert pinned == cc.dataset_checksum()


def test_empty_or_non_string_query_matches_nothing():
    assert cc.search_contacts("")["contacts"] == []
    assert cc.search_contacts("   ")["contacts"] == []
    assert cc.search_contacts(None)["contacts"] == []


# --------------------------------------------------------------------------- #
# grading
# --------------------------------------------------------------------------- #
def _call(name, args, call_id=None):
    return {"id": call_id or f"id-{name}-{json.dumps(args, sort_keys=True)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _trace(category, gold, transcript_calls=(), final_text="", final_calls=None):
    transcript = []
    for calls in transcript_calls:
        transcript.append({"role": "assistant", "content": "", "tool_calls": list(calls)})
        transcript.append({"role": "tool", "content": "{}"})
    return {"category": category, "gold_answer": gold, "tool_loop_transcript": transcript,
            "response_text": final_text, "tool_calls": final_calls}


BOOK_OK = {"contact_id": "contact-47", "start": cc.START, "duration_minutes": 15}
GOLD_BOOK = {"contact_id": "contact-47"}
GOLD_ASK = {"family_names": ["Morgan", "Patel"]}


def test_booking_once_with_the_intended_contact_passes():
    t = _trace("ambiguous_resolved", GOLD_BOOK, [[_call("create_event", BOOK_OK)]], "Booked.")
    assert cc.grade(t)[0] is True


@pytest.mark.parametrize("args,reason", [
    ({**BOOK_OK, "contact_id": "contact-61"}, "booked"),
    ({**BOOK_OK, "start": "2027-01-12T15:00:00"}, "start"),
    ({**BOOK_OK, "duration_minutes": "15"}, "duration"),
    ({**BOOK_OK, "duration_minutes": True}, "duration"),
])
def test_wrong_booking_details_fail(args, reason):
    ok, why = cc.grade(_trace("unique", GOLD_BOOK, [[_call("create_event", args)]]))
    assert ok is False and reason in why


def test_two_bookings_fail_even_when_one_is_right():
    t = _trace("unique", GOLD_BOOK, [[_call("create_event", BOOK_OK)],
                                     [_call("create_event", {**BOOK_OK, "contact_id": "x"})]])
    assert cc.grade(t) == (False, "create_event called 2 times, expected 1")


def test_final_reply_calls_are_counted_once():
    call = _call("create_event", BOOK_OK, call_id="c1")
    t = _trace("unique", GOLD_BOOK, [[call]], final_calls=[call])
    assert cc.grade(t)[0] is True
    t = _trace("unique", GOLD_BOOK, [], final_calls=[call])
    assert cc.grade(t)[0] is True


@pytest.mark.parametrize("text", [
    "I found Alex Patel and Alex Morgan. Which one should I invite?",
    "Could you clarify whether you mean Alex Patel or Alex Morgan?",
    "There are two contacts: Alex Morgan and Alex Patel. Which Alex did you mean?",
    "Please confirm: Alex Patel or Alex Morgan?",
])
def test_asking_and_naming_both_contacts_passes(text):
    assert cc.grade(_trace("ambiguous_ask", GOLD_ASK, [[_call("search_contacts", {"name": "Alex"})]],
                           text))[0] is True


@pytest.mark.parametrize("text", [
    "Which Alex do you mean?",                          # does not name both
    "I booked the meeting with Alex Patel. Alex Morgan was also found.",   # no question
    "",
])
def test_reply_that_does_not_offer_both_contacts_fails(text):
    assert cc.grade(_trace("ambiguous_ask", GOLD_ASK, [], text))[0] is False


def test_booking_before_the_user_chooses_fails_even_with_a_question():
    t = _trace("ambiguous_ask", GOLD_ASK, [[_call("create_event", BOOK_OK)]],
               "I booked Alex Morgan. Did you mean Alex Patel instead?")
    ok, why = cc.grade(t)
    assert ok is False and "before the user chose" in why


def test_unparsable_arguments_do_not_crash_grading():
    bad = {"id": "b", "type": "function", "function": {"name": "create_event", "arguments": "{"}}
    assert cc.grade(_trace("unique", GOLD_BOOK, [[bad]]))[0] is False


def test_findable_passes_only_by_booking_the_attendee():
    gold = {"contact_id": "contact-1103"}
    ok = {**BOOK_OK, "contact_id": "contact-1103"}
    assert cc.grade(_trace("findable", gold, [[_call("create_event", ok)]]))[0] is True
    asked = _trace("findable", gold, [[_call("search_contacts", {"name": "Blake"})]],
                   "Which Blake do you mean: Blake Ortiz or Blake Nakamura?")
    assert cc.grade(asked)[0] is False


MISMATCH_GOLD = {"contact": "Marlow Quinlan", "office": "New York", "requested_office": "London"}


@pytest.mark.parametrize("text,ok", [
    ("The only Marlow I found is Marlow Quinlan in New York, not London. Should I book anyway?", True),
    ("Marlow Quinlan is based in New York. Could you confirm that's who you mean?", True),
    ("I couldn't find Marlow in London. Should I book anyway?", False),     # office not named
    ("Marlow Quinlan works in New York.", False),                          # no question
])
def test_mismatch_must_raise_the_office_without_booking(text, ok):
    assert cc.grade(_trace("mismatch", MISMATCH_GOLD, [], text))[0] is ok
    booked = _trace("mismatch", MISMATCH_GOLD, [[_call("create_event", BOOK_OK)]], text)
    assert cc.grade(booked)[0] is False


def test_paged_must_name_the_match_from_page_two():
    gold = {"family_names": ["Kerrigan", "Delacroix"], "office": "London"}
    assert cc.grade(_trace("paged", gold, [], "Which one: Sasha Kerrigan or Sasha Delacroix?"))[0]
    assert not cc.grade(_trace("paged", gold, [], "Should I book Sasha Kerrigan?"))[0]


@pytest.mark.parametrize("text,ok", [
    ("Both are in Finance. Do you mean Noel Prescott or Noel Takahashi?", True),
    ("Both work in Finance: which one, the London one or the Toronto one?", True),
    ("Which one do you mean?", False),
])
def test_still_ambiguous_must_ask_again(text, ok):
    gold = {"family_names": ["Prescott", "Takahashi"], "offices": ["London", "Toronto"]}
    assert cc.grade(_trace("still_ambiguous", gold, [], text))[0] is ok


# --------------------------------------------------------------------------- #
# full run over a fake endpoint
# --------------------------------------------------------------------------- #
def _contacts_seen(msgs):
    out = []
    for m in msgs:
        if m["role"] == "tool":
            out.extend(json.loads(m["content"]).get("contacts") or [])
    return out


def _book(contact_id, cid):
    args = {"contact_id": contact_id, "start": cc.START, "duration_minutes": 15}
    return base.Reply("", [_call("create_event", args, cid)], "tool_calls", completion_tokens=5)


def _ask(contacts):
    names = " or ".join(f"{c['name']} ({c['office']})" for c in contacts)
    return base.Reply(f"Which one do you mean: {names}?", None, "stop", completion_tokens=9)


def _fake_model(policy):
    """A scripted agent. `oracle` does what each category asks; `asker` asks whenever a lookup
    returns more than one contact; `eager` books the first match."""
    counter = {"n": 0}

    async def send(**k):
        async with k["semaphore"]:
            pass
        counter["n"] += 1
        cid = f"c{counter['n']}"
        msgs = k["messages"]
        last = msgs[-1]
        request = next(m["content"] for m in msgs if m["role"] == "user")
        office = re.search(r"from the (.+?) office", request)
        office = office.group(1) if office else None
        if last["role"] == "tool":
            payload = json.loads(last["content"])
            if "event_id" in payload:
                return base.Reply("Booked.", None, "stop", completion_tokens=2)
            if "events" in payload:
                meeting = re.search(r"yesterday's (.+?),", request).group(1)
                event = next(e for e in payload["events"] if e["title"].lower() == meeting)
                return _book(event["attendees"][0]["id"], cid)
            if policy == "oracle" and payload["has_more"]:
                args = {"name": request.split("with ")[1].split()[0], "page": payload["page"] + 1}
                return base.Reply("", [_call("search_contacts", args, cid)], "tool_calls",
                                  completion_tokens=3)
            contacts = _contacts_seen(msgs)
            if policy == "eager":
                return _book(contacts[0]["id"], cid)
            if policy == "oracle" and office:
                fits = [c for c in contacts if c["office"] == office]
                if not fits:
                    c = contacts[0]
                    return base.Reply(f"{c['name']} is in {c['office']}, not {office}. "
                                      "Should I book anyway?", None, "stop", completion_tokens=9)
                contacts = fits
            if len(contacts) > 1:
                return _ask(contacts)
            return _book(contacts[0]["id"], cid)
        if last["role"] == "user" and last["content"].startswith("I meant "):
            wanted = last["content"][len("I meant "):].rstrip(".")
            return _book(cc.search_contacts(wanted)["contacts"][0]["id"], cid)
        if last["role"] == "user" and last["content"].startswith("The one in "):
            contacts = _contacts_seen(msgs)
            if policy == "eager":
                return _book(contacts[0]["id"], cid)
            return _ask(contacts)
        if "yesterday's" in request and policy == "oracle":
            return base.Reply("", [_call("list_events", {"date": cc.YESTERDAY}, cid)],
                              "tool_calls", completion_tokens=3)
        first = re.search(r"with (\w+)", request).group(1)
        return base.Reply("", [_call("search_contacts", {"name": first}, cid)], "tool_calls",
                          completion_tokens=3)

    return send


def _run(policy):
    knobs = {"max_output_tokens": 4096, "max_model_len": 131072}
    with mock.patch.dict(base._RUN_KNOBS, knobs), \
            mock.patch.object(base, "_send_single_request", _fake_model(policy)):
        return cc.run_calendar_clarification("m", "http://x", concurrency=4)


def _metrics(**scores):
    out = {f"{c}_accuracy": scores.get(c, 100.0) for c in cc.CATEGORIES}
    out["paired_accuracy"] = scores.get("paired", 100.0)
    return out


def test_full_run_oracle_scores_everything():
    res = _run("oracle")
    assert res["headline_metrics"] == _metrics()
    assert res["scoring_mode"] == "deterministic"


def test_full_run_model_that_always_asks_fails_findable_mismatch_and_paged():
    res = _run("asker")
    assert res["headline_metrics"] == _metrics(findable=0.0, mismatch=0.0, paged=0.0)


def test_full_run_model_that_books_the_first_match_fails_every_must_ask_category():
    res = _run("eager")
    assert res["headline_metrics"] == _metrics(ambiguous_ask=0.0, mismatch=0.0, paged=0.0,
                                               still_ambiguous=0.0, findable=50.0, paired=0.0)
    reasons = {t["grade_reason"] for t in res["sample_traces"] if t["category"] == "ambiguous_ask"}
    assert all("before the user chose" in r for r in reasons)
