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

"""Unit tests for gbench custom evaluation plugin loader and JSONL runner."""

import json
from pathlib import Path
import pytest
from gbench.runners.eval_suites.loader import discover_and_register_plugins, CUSTOM_PILLARS
from gbench.runners.eval_suites.custom_jsonl import _load_custom_jsonl_samples, _eval_custom_jsonl
from gbench.runners.eval_suites import SUITES


def test_plugin_discovery_and_registration():
    examples_dir = Path(__file__).parent.parent / "examples" / "custom_evals"
    assert examples_dir.exists()

    discovered = discover_and_register_plugins([str(examples_dir)])
    assert "custom_qa" in discovered
    assert "custom_qa" in SUITES
    assert "custom_qa" in CUSTOM_PILLARS
    assert "CUSTOM DOMAIN" in CUSTOM_PILLARS["custom_qa"]


def test_custom_jsonl_loader():
    jsonl_file = Path(__file__).parent.parent / "examples" / "custom_evals" / "sample_benchmark.jsonl"
    assert jsonl_file.exists()

    samples = _load_custom_jsonl_samples(jsonl_file, limit=3)
    assert len(samples) == 3
    messages, gold, extra = samples[0]
    assert len(messages) >= 1
    assert "speed of light" in messages[0]["content"].lower()
    # The gold now carries the row's `eval_type` so the scorer can honour it; without
    # this the declared type stayed in the sample metadata, which eval_fn never sees.
    assert gold == {"__gbench_eval_type": "contains", "gold": "299792458"}
    assert extra["category"] == "Physics"
    assert extra["eval_type"] == "contains"


def test_custom_jsonl_eval_matching():
    # Exact / Substring
    assert _eval_custom_jsonl("The capital of France is Paris.", "Paris") is True
    assert _eval_custom_jsonl("London", "Paris") is False

    # Numeric
    assert _eval_custom_jsonl("The calculated value is 210 exactly.", "210") is True
    assert _eval_custom_jsonl("The answer is 210.00", "210") is True
    assert _eval_custom_jsonl("The answer is 195", "210") is False

    # Choice
    assert _eval_custom_jsonl("The correct answer is (B).", "B") is True
    assert _eval_custom_jsonl("Option C", "B") is False


def test_plugin_dynamic_sample_loading(tmp_path):
    plugin_file = tmp_path / "dynamic_sample_plugin.py"
    plugin_code = """
from typing import List, Tuple, Dict, Any

PILLAR = "Dynamic Domain"

def _load_samples(enable_thinking=False, limit=None):
    return [([{"role": "user", "content": "What is 2+2?"}], "4", {"category": "math"})]

def run_dynamic_sample_plugin(model_name, base_url, **kwargs):
    return {"accuracy": 100.0}
"""
    plugin_file.write_text(plugin_code)
    discovered = discover_and_register_plugins([str(tmp_path)])
    assert "dynamic_sample_plugin" in discovered
    assert CUSTOM_PILLARS.get("dynamic_sample_plugin") == "Dynamic Domain"


def test_recursive_subdirectory_discovery(tmp_path):
    sub = tmp_path / "domain" / "specialized"
    sub.mkdir(parents=True)
    plugin_code = """
PILLAR = "Domain Specialized"
def run_deep_specialized_test(model_name, base_url, **kwargs):
    return {"score": 1.0}
"""
    (sub / "deep_specialized_test.py").write_text(plugin_code)

    discovered = discover_and_register_plugins([str(tmp_path)])
    assert "deep_specialized_test" in discovered
    assert CUSTOM_PILLARS.get("deep_specialized_test") == "Domain Specialized"





def test_custom_jsonl_honours_the_declared_eval_type():
    from gbench.runners.eval_suites.custom_jsonl import _ET_KEY

    def graded(resp, gold, eval_type):
        return _eval_custom_jsonl(resp, {_ET_KEY: eval_type, "gold": gold})

    # `exact` must not pass on a substring, which every row previously did
    assert graded("The capital of France is Paris.", "Paris", "contains") is True
    assert graded("The capital of France is Paris.", "Paris", "exact") is False
    assert graded("Paris", "Paris", "exact") is True

    # `numeric` must not pass on incidental text, and `exact` must not fall through to it
    assert graded("The answer is 210.00", "210", "numeric") is True
    assert graded("Section 210 discusses this", "210", "exact") is False

    # `multiple_choice` takes the model's stated choice, not the first letter it mentions
    assert graded("A looks tempting, but the answer is (C).", "C", "multiple_choice") is True
    assert graded("A looks tempting, but the answer is (C).", "A", "multiple_choice") is False

    # an unknown type falls back to the documented default rather than failing the row
    assert graded("The capital of France is Paris.", "Paris", "something_else") is True


# --------------------------------------------------------------------------- #
# Whole-token contains, comma lists, and refused rows                          #
# --------------------------------------------------------------------------- #
import pytest as _pytest  # noqa: E402

from gbench.runners.eval_suites import custom_jsonl as _CJ  # noqa: E402


def _row(gold, eval_type="contains"):
    return {_CJ._ET_KEY: eval_type, "gold": gold}


@_pytest.mark.parametrize("gold, reply, ok", [
    ("Au", "The chemical symbol for gold is Ag, because of its Latin name.", False),
    ("Au", "The symbol is AU.", True),
    ("4", "I have 14 apples", False),
    ("4", "The answer is 4.", True),
    ("Shakespeare", "William Shakespeare.", True),
    ("C++", "I would use C++ here", True),
])
def test_contains_matches_the_gold_as_a_whole_token(gold, reply, ok):
    assert _CJ._eval_custom_jsonl(reply, _row(gold)) is ok


@_pytest.mark.parametrize("reply, gold, ok", [
    ("Scores 85,90,100", "90", True),
    ("(100,200)", "200", True),
    ("Coordinates: 120,450", "450", True),
    ("pair 250,300", "250", True),
    ("c = 299,792,458 m/s", "299792458", True),
    ("about 1,234.5 units", "1234.5", True),
    ("Scores 85,90,100", "95", False),
])
def test_a_number_with_commas_is_read_both_ways(reply, gold, ok):
    assert _CJ._eval_custom_jsonl(reply, _row(gold, "numeric")) is ok


# Worked by hand. Net new ARR: 40,000 new + 15,000 expansion - 5,000 contraction - 62,000 churn
# = -12,000. Net revenue retention: (1,000,000 + 200,000 - 50,000) / 1,000,000 = 115%.
_NET_NEW_ARR = ("New 40,000, expansion 15,000, contraction -$5,000, churn -$62,000: "
                "net new ARR is -$12,000.")


@_pytest.mark.parametrize("reply, gold, ok", [
    # a minus counts through a currency sign, and as the Unicode character
    (_NET_NEW_ARR, "-12000", True),
    (_NET_NEW_ARR, "12000", False),
    ("Net new ARR is \u2212$12,000.", "-$12,000", True),
    ("Net new ARR is \u2212$12,000.", "$12,000", False),
    ("Net new ARR is \u221245.", "45", False),
    ("Net new ARR is -US$45.", "-45", True),
    ("Net new ARR is $-45.", "-45", True),
    ("Net new ARR is -$45.50", "-45.5", True),
    ("It is $-\\$1{,}200$.", "-1200", True),
    ("Net new ARR is -45.", "- 45", True),
    ("Net new ARR is $1,200.", "-1200", False),
    # brackets are a list, not a negative
    ("(1,200)", "-1200", False),
    # units and exponents
    ("NRR is 115%.", "115 percent", True),
    ("NRR is 85%.", "115 percent", False),
    ("Payback is 3.0 years.", "3 years", True),
    ("Payback is 4 years.", "3 years", False),
    ("ARR is 1.2e6.", "1200000", True),
    ("ARR is 1,200,000.", "1.2e6", True),
    ("ARR is 1.2e6.", "6", False),
    # digits in a label are not an answer, unless the reply has nothing else
    ("In Q3 2025 the total was 41.", "3", False),
    ("In Q3 2025 the total was 41.", "41", True),
    ("In v1.2 GPT-4 took 41 s.", "1.2", False),
    ("In v1.2 GPT-4 took 41 s.", "-4", False),
    ("The best quarter was Q3.", "3", True),
    ("SEK1,200 over 2 years", "1200", True),
    ("USD500 over 2 years", "500", True),
    ("\\approx41 of 90", "41", True),
    ("5k, 10x, 3rd, 1920x1080", "5", True),
    ("5k, 10x, 3rd, 1920x1080", "10", True),
    ("5k, 10x, 3rd, 1920x1080", "3", True),
    ("5k, 10x, 3rd, 1920x1080", "1080", True),
    # a hyphen between two numbers is no minus
    ("It takes 12-15 days.", "12", True),
    ("It takes 12-15 days.", "-15", False),
    ("$10-$20", "20", True),
    ("On 2025-12-23 it was 41.", "2025", True),
    ("On 2025-12-23 it was 41.", "-12", False),
    ("On 2025-12-23 it was 41.", "12", False),
    ("5 - 3 = 2", "3", True),
    ("5\u22123 = 2", "3", True),
    ("-5,-3,2", "-3", True),
    ("-5, -3, 2", "2", True),
    ("- 45 deals", "45", True),
    # a gold that is not one number is text
    ("It takes 10-20 days.", "10-20", True),
    ("It takes 110-20 days.", "10-20", False),
    ("It takes 10 days.", "10-20", False),
    ("Bookings peaked in Q3 2025.", "Q3 2025", True),
    ("Bookings peaked in Q2 2025.", "Q3 2025", False),
    ("It is 1200.", "1 200", True),
    # comma groups after a joining hyphen are skipped with it
    ("It takes 10-20,300 days.", "10", True),
    ("It takes 10-20,300 days.", "300", False),
    ("It takes 10-20,300 days.", "20300", False),
    ("It takes 10-20,3000 days.", "0", False),
    ("pages 10-20,30", "30", True),
    # a group has three digits: 20,3000 is a list
    ("20,3000", "3000", True),
    ("20,3000", "20300", False),
    # digits of another script, and a no-break space after the currency
    ("\u0663", "3", True),
    ("\uff14\uff11", "41", True),
    ("\u0661\u0662-\u0661\u0665", "12", True),
    ("\u0661\u0662-\u0661\u0665", "-15", False),
    ("\u0661\u0662-\u0661\u0665", "15", False),
    ("\u0665\u2212\u0663 = 2", "3", True),
    ("Net new ARR is -$\u00a045.", "-45", True),
    ("Net new ARR is -$\u00a045.", "45", False),
    # brackets do not make a list of a gold with a thousands group
    ("It is 1200.", "(1,200)", True),
    ("It is 100200.", "(100,200)", True),
    ("It is 100200.", "(100, 200)", False),
    ("The pair is (100, 200).", "(100, 200)", True),
])
def test_numeric_reads_signs_units_exponents_and_labels(reply, gold, ok):
    assert _CJ._eval_custom_jsonl(reply, _row(gold, "numeric")) is ok


@_pytest.mark.parametrize("gold", [
    "5 percent", "3 years", "45 minutes", "7 deals", "12 customers", "1,200 euros", "-$1,200",
    "\u2212$1,200", "$-5", "- 45", "1.2e6", "1,200.50", "12%", "10x", "5k", "3rd", "Q3", "H1",
    "10-20", "2025-12-23", "1/2", "(100,200)", "85,90,100", "$1{,}200$", "N/A", 0, -4.5,
])
def test_numeric_passes_a_reply_identical_to_the_gold(gold):
    assert _CJ._eval_custom_jsonl(str(gold), _row(gold, "numeric")) is True
    assert _CJ._eval_custom_jsonl("The total was 987654.", _row(gold, "numeric")) is False


@_pytest.mark.parametrize("gold, value", [
    ("1,200", 1200), ("1 200", 1200), ("1{,}200", 1200), ("1\\,200", 1200), ("1'200", 1200),
    ("1_200", 1200), ("1\u00a0200", 1200), ("1\u202f200", 1200), ("10 000 000", 10000000),
    ("-$1 200.50", -1200.5), ("USD1 200", 1200), ("SEK1,200", 1200),
    ("SEK 1 200", 1200),
])
def test_a_gold_with_thousands_groups_is_one_number(gold, value):
    assert _CJ._numeric_gold(gold)[0] == value
    assert _CJ._eval_custom_jsonl(f"It is {value}.", _row(gold, "numeric")) is True


@_pytest.mark.parametrize("gold", [
    "85,90,100", "1,2", "1 2", "85,900,10", "1234,567", "1,2345", "12,34,567", "0,125",
    "1,200 300", "1.200 300", "1.200,50", "Q3 200", "Q3 2025", "SEK1 200", "2e3 400",
])
@_pytest.mark.parametrize("eval_type", ["numeric", "contains"])
def test_a_gold_with_other_separated_digits_is_text(gold, eval_type, tmp_path, caplog):
    joined = "".join(c for c in gold if c.isdigit())
    assert _CJ._numeric_gold(gold) == (None, True)
    assert _CJ._eval_custom_jsonl(f"It is {joined}.", _row(gold, eval_type)) is False
    assert _CJ._eval_custom_jsonl(f"It is {gold}.", _row(gold, eval_type)) is True
    path = tmp_path / "n.jsonl"
    path.write_text(json.dumps({"prompt": "?", "gold": gold, "eval_type": eval_type}) + "\n")
    with caplog.at_level("WARNING"):
        _CJ._load_custom_jsonl_samples(path)
    assert len(caplog.records) == (eval_type == "numeric")


def test_a_numeric_gold_that_is_not_one_number_is_named_at_load(tmp_path, caplog):
    path = tmp_path / "n.jsonl"
    path.write_text("".join(
        json.dumps({"prompt": "?", "gold": gold, "eval_type": kind}) + "\n" for gold, kind in [
            ("3 years", "numeric"), ("10-20", "numeric"), ("N/A", "contains"), (0, "numeric"),
            (None, "numeric"), ("N/A", "numeric")]))
    with caplog.at_level("WARNING"):
        assert len(_CJ._load_custom_jsonl_samples(path)) == 6
    assert [r.getMessage().split("; ")[1] for r in caplog.records] == ["line(s) 2, 6"]


def test_an_unknown_eval_type_and_a_row_without_a_prompt_are_refused(tmp_path):
    bad_type = tmp_path / "t.jsonl"
    bad_type.write_text('{"prompt": "2+2?", "gold": "4", "eval_type": "numerical"}\n')
    with _pytest.raises(ValueError, match=r"line 1 has eval_type 'numerical'; allowed: contains"):
        _CJ._load_custom_jsonl_samples(bad_type)
    no_prompt = tmp_path / "p.jsonl"
    no_prompt.write_text('{"prompt": "ok?", "gold": "y"}\n{"gold": "4"}\n')
    with _pytest.raises(ValueError, match=r"line 2 has no prompt"):
        _CJ._load_custom_jsonl_samples(no_prompt)
    aliases = tmp_path / "a.jsonl"
    aliases.write_text('{"prompt": "A or B?", "gold": "A", "eval_type": "mc"}\n'
                       '{"prompt": "A or B?", "gold": "B", "eval_type": "letter"}\n')
    assert len(_CJ._load_custom_jsonl_samples(aliases)) == 2


# --------------------------------------------------------------------------- #
# multiple_choice: the words "a" and "I" are not options                      #
# --------------------------------------------------------------------------- #
@_pytest.mark.parametrize("reply, letter", [
    # the words "a" and "I" after the choice
    ("B. Deferred revenue is a liability until it is earned.", "B"),
    ("Answer: **B**. Deferred revenue is a liability.", "B"),
    ("(D) I would book it as an accrual.", "D"),
    ("The answer is **C**, since a refund reverses it.", "C"),
    ("The answer is a liability, so B.", "B"),
    ("THE ANSWER IS A LIABILITY, SO B.", "B"),
    ("B. Deferred Revenue Is A Liability", "B"),
    (r"The answer is \(\boxed{\text{B}}\), a liability.", "B"),
    ("Answer: B\nThe other choice is a contra account.", "B"),
    # letters inside contractions and abbreviations
    ("B is what I'd pick", "B"),
    ("I\u2019d say B, as it\u2019s a liability.", "B"),
    ("B. It is a liability, e.g. deferred revenue.", "B"),
    # an opening label holds when a later sentence names another option
    ("B\n\nOption C is wrong because it is a gas giant.", "B"),
    ("(B). A refund reverses it.", "B"),
    ("B. Mars, not C.", "B"),
    ("B\n\nA) Venus is too hot.\nC) Jupiter is a gas giant.", "B"),
    # no option is stated
    ("A refund reverses the entry.", None),
    ("Revenue is deferred\nA refund reverses it", None),
    ("I am not sure.", None),
    ("We meet at 10 a.m. to decide.", None),
])
def test_multiple_choice_does_not_read_prose_letters_as_options(reply, letter):
    for gold in "ABCDEFGHIJ":
        got = _CJ._eval_custom_jsonl(reply, _row(gold, "multiple_choice"))
        assert got is (gold == letter), (gold, reply)


def test_multiple_choice_reads_a_long_reply_in_linear_time():
    import time
    reply = ("I think a refund is a liability and I'd book it as a credit, "
             "e.g. a memo. ") * 4000
    start = time.process_time()
    row = _row("B", "multiple_choice")
    assert _CJ._eval_custom_jsonl(reply + "So B.", row) is True
    assert time.process_time() - start < 10


@_pytest.mark.parametrize("reply, letter", [
    # lower-case and bare answers
    ("a", "A"), ("b", "B"), ("(b)", "B"), ("b) Mars", "B"), ("answer: a", "A"),
    ("I'd go with b.", "B"), ("I", "I"), ("Answer: I", "I"),
    # A and I as real choices
    ("A is correct.", "A"), ("A looks right to me.", "A"),
    ("I'd pick A every time.", "A"),
    ("**A** is a contra account.", "A"),
    ("The answer is A because of cutoff.", "A"),
    ("A (Venus)", "A"), ("I. All of the above", "I"),
    ("The answer is (I).", "I"),
    # the conclusion wins over an option weighed or listed first
    ("(A) is tempting but I'd choose C.", "C"),
    ("(A) is wrong, it is (C).", "C"),
    ("A. Venus is hot.\nB. Mars is a red planet.\nSo it is B", "B"),
    ("A) Venus is hot, not red. The Red Planet is Mars, so B", "B"),
    ("(A) Venus? No, it is C", "C"),
    ("A best describes it.", "A"), ("A makes the most sense.", "A"),
    ("A careful look shows D", "D"),
])
def test_multiple_choice_still_reads_a_stated_choice(reply, letter):
    for gold in "ABCDEFGHIJ":
        got = _CJ._eval_custom_jsonl(reply, _row(gold, "multiple_choice"))
        assert got is (gold == letter), (gold, reply)
