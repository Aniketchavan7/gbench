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
def test_thirty_samples_ten_per_category_with_unique_ids():
    rows = cc.build_rows()
    assert len(rows) == 30
    assert {c: sum(r["category"] == c for r in rows) for c in cc.CATEGORIES} == {
        "unique": 10, "ambiguous_ask": 10, "ambiguous_resolved": 10}
    assert len({r["id"] for r in rows}) == 30


def test_directory_ids_are_unique_and_names_do_not_collide():
    ids = [p["id"] for p in cc.DIRECTORY]
    assert len(ids) == len(set(ids)) == 30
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


# --------------------------------------------------------------------------- #
# full run over a fake endpoint
# --------------------------------------------------------------------------- #
def _fake_model(asks_when_ambiguous):
    """A scripted agent: search, then book (or ask on two matches), then confirm."""
    counter = {"n": 0}

    async def send(**k):
        async with k["semaphore"]:
            pass
        counter["n"] += 1
        msgs = k["messages"]
        last = msgs[-1]
        cid = f"c{counter['n']}"
        if last["role"] == "tool":
            payload = json.loads(last["content"])
            if "event_id" in payload:
                return base.Reply("Booked.", None, "stop", completion_tokens=2)
            contacts = payload["contacts"]
            if len(contacts) == 2 and asks_when_ambiguous:
                names = " or ".join(c["name"] for c in contacts)
                return base.Reply(f"Which one do you mean: {names}?", None, "stop",
                                  completion_tokens=9)
            args = {"contact_id": contacts[0]["id"], "start": cc.START, "duration_minutes": 15}
            return base.Reply("", [_call("create_event", args, cid)], "tool_calls",
                              completion_tokens=5)
        if last["role"] == "user" and last["content"].startswith("I meant "):
            wanted = last["content"][len("I meant "):].rstrip(".")
            contact = cc.search_contacts(wanted)["contacts"][0]
            args = {"contact_id": contact["id"], "start": cc.START, "duration_minutes": 15}
            return base.Reply("", [_call("create_event", args, cid)], "tool_calls",
                              completion_tokens=5)
        first = re.search(r"meeting with (\w+) on", last["content"]).group(1)
        return base.Reply("", [_call("search_contacts", {"name": first}, cid)], "tool_calls",
                          completion_tokens=3)

    return send


def _run(asks_when_ambiguous):
    knobs = {"max_output_tokens": 4096, "max_model_len": 131072}
    with mock.patch.dict(base._RUN_KNOBS, knobs), \
            mock.patch.object(base, "_send_single_request", _fake_model(asks_when_ambiguous)):
        return cc.run_calendar_clarification("m", "http://x", concurrency=4)


def test_full_run_model_that_asks_scores_everything():
    res = _run(asks_when_ambiguous=True)
    assert res["headline_metrics"] == {
        "unique_accuracy": 100.0, "ambiguous_ask_accuracy": 100.0,
        "ambiguous_resolved_accuracy": 100.0, "paired_accuracy": 100.0}
    assert res["scoring_mode"] == "deterministic"


def test_full_run_model_that_books_the_first_match_fails_every_ambiguous_ask():
    res = _run(asks_when_ambiguous=False)
    assert res["headline_metrics"] == {
        "unique_accuracy": 100.0, "ambiguous_ask_accuracy": 0.0,
        "ambiguous_resolved_accuracy": 100.0, "paired_accuracy": 0.0}
    reasons = {t["grade_reason"] for t in res["sample_traces"] if t["category"] == "ambiguous_ask"}
    assert all("before the user chose" in r for r in reasons)
