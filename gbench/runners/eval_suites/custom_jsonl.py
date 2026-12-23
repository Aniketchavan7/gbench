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

"""Generic JSONL Evaluation Suite runner for zero-code custom benchmark evaluation."""

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from .base import run_eval_suite
from .fc_common import base_suite_plan, run_attempts

logger = logging.getLogger(__name__)


def _load_custom_jsonl_samples(
    jsonl_path: Union[str, Path],
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    """Load evaluation samples from a user-provided JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom JSONL evaluation dataset not found: {path}")

    samples = []
    text_golds = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # 1. Format messages
            if "messages" in item and isinstance(item["messages"], list):
                messages = item["messages"]
            elif "prompt" in item:
                messages = [{"role": "user", "content": item["prompt"]}]
            elif "question" in item:
                messages = [{"role": "user", "content": item["question"]}]
            elif "input" in item:
                messages = [{"role": "user", "content": item["input"]}]
            else:
                # A row with nothing to send would silently shrink the denominator.
                raise ValueError(
                    f"custom_jsonl: {path.name} line {idx + 1} has no prompt (one of "
                    "`messages`, `prompt`, `question`, `input`); fix or remove the row")

            # 2. Extract gold answer & eval_type.
            # First PRESENT key wins, by presence not truthiness: an `or` chain dropped a
            # legitimately falsy gold (0, 0.0, "", False) through to the next key and left
            # the row with gold=None, i.e. unscorable (always wrong).
            gold = None
            for _gk in ("gold", "answer", "gold_answer", "target"):
                if _gk in item:
                    gold = item[_gk]
                    break
            eval_type = str(item.get("eval_type") or "contains").lower().strip()
            if eval_type not in EVAL_TYPES + _MC_ALIASES:
                # A misspelled strict type must not fall back to the lenient `contains`.
                raise ValueError(
                    f"custom_jsonl: {path.name} line {idx + 1} has eval_type {eval_type!r}; "
                    f"allowed: {', '.join(EVAL_TYPES + _MC_ALIASES)}")
            gold_str = "" if gold is None else str(gold).strip()
            if (eval_type == "numeric" and gold_str
                    and _numeric_gold(gold_str)[0] is None):
                text_golds.append(idx + 1)
            category = str(item.get("category") or item.get("domain") or "default")

            extra = {
                "eval_type": eval_type,
                "category": category,
            }
            # The scorer only receives (response, gold), so a per-row `eval_type` recorded
            # in the sample metadata never reached it: every row was graded with every
            # strategy at once, and `"eval_type": "exact"` still passed on containment.
            samples.append((messages, {_ET_KEY: eval_type, "gold": gold}, extra))
            if limit is not None and len(samples) >= limit:
                break

    if text_golds:
        # Not an error: such a file has always loaded, like one with rows that
        # have no gold.
        logger.warning(
            f"custom_jsonl: {path.name} has numeric rows whose gold is not one "
            "number, matched as text instead; line(s) "
            f"{', '.join(map(str, text_golds))}")
    logger.info(f"Loaded {len(samples)} custom evaluation samples from {path.name}")
    return samples


_ET_KEY = "__gbench_eval_type"

#: `eval_type` values a row may declare. `contains` stays the default so existing files
#: score exactly as before; the others narrow the check to what the row asked for.
EVAL_TYPES = ("contains", "exact", "numeric", "multiple_choice")
#: Accepted spellings of `multiple_choice`.
_MC_ALIASES = ("mc", "letter")


#: A gold that is a number and nothing else. A sign, commas, decimals, an
#: exponent, a percent sign and a currency symbol ($, cent, pound, yen, euro,
#: rupee) are allowed; a unit, a scale word or a letter is not.
_CURRENCY = "[$\u00a2\u00a3\u00a5\u20ac\u20b9]"
_NUMERIC_GOLD_RE = re.compile(
    rf"[-+]?\s*{_CURRENCY}?\s*[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)"
    rf"(?:[eE][-+]?\d+)?\s*(?:%|{_CURRENCY})?", re.ASCII)


#: Hyphen-minus and the Unicode minus sign.
_MINUS = "[-\u2212]"
#: Currency between a minus and its number (-$5, -US$5, -USD 5); LaTeX
#: escapes the dollar sign.
_CODE = "(?:USD|EUR|GBP|JPY|CNY|INR|CAD|AUD|CHF|Rs)"
_MONEY = rf"(?:{_CODE}|[A-Z]{{0,3}}\\?{_CURRENCY})\s?"
#: A group has exactly three digits and the first does not start with 0, so
#: 20,3000 and 0,125 are lists.
_GROUPED = r"(?!0)\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?"
#: A number in a text: comma-grouped thousands (299,792,458 or 1,234.5) read
#: as one number, else a plain integer or decimal, with its exponent if any.
#: `label`: a word that starts with a letter and holds digits (Q3, v1.2,
#: GPT-4). Not a label: a currency code (USD500), a factor (x3), a LaTeX
#: command (\approx41), grouped thousands (SEK1,200).
#: `joined`: a hyphen after a digit, a letter or a percent sign (10-20,
#: 2025-12-23), which is not a minus.
#: Unlike _NUMERIC_GOLD_RE this has no re.ASCII: a reply may write its number
#: in another script's digits (Arabic-Indic, full-width), which float() reads,
#: and a no-break space may stand between a currency and its number.
_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z\d\\])(?!(?:{_CODE}|[xX])\d)"
    rf"(?P<label>[A-Za-z]+(?!{_GROUPED})[-_]?\d[A-Za-z\d]*(?:\.\d+)*)"
    rf"|(?:(?P<joined>(?:(?<=[A-Za-z\d%])|(?<=\d{_CURRENCY}))-)"
    rf"|(?P<sign>(?<![A-Za-z\d%])(?<!\d{_CURRENCY}){_MINUS})(?:{_MONEY})?)?"
    rf"(?P<num>{_GROUPED}|\d*\.?\d+)(?P<exp>[eE][-+]?\d+(?![A-Za-z]*\d))?")

#: What may separate the digit groups of a gold: 1,200; 1 200; 1'200; 1_200;
#: LaTeX 1{,}200 and 1\,200.
_GOLD_SEPARATOR = r"(?:\{,\}|\\,|[\s,'_\u2019])"
_GOLD_RUN_RE = re.compile(rf"\d+(?:{_GOLD_SEPARATOR}\d+)+")
#: A run that is one number: groups of three after the first, all with the
#: same separator. 85,90,100; 1,2; 1234,567 and 1,200 300 are not.
_GOLD_THOUSANDS_RE = re.compile(
    rf"(?!0)\d{{1,3}}(?P<sep>{_GOLD_SEPARATOR})\d{{3}}(?:(?P=sep)\d{{3}})*")


def _numbers(text: str) -> List[float]:
    """The numbers in `text`. One with commas is read both ways: as one
    comma-grouped number (299,792,458) and as a list (85,90,100). The digits
    of a label (Q3) count only when the text has no other number."""
    values: List[float] = []
    labels: List[float] = []
    for m in _NUMBER_RE.finditer(text.replace("{,}", ",")):
        if m["joined"]:
            continue
        if m["label"]:
            labels += map(float, re.findall(r"\d*\.?\d+", m["label"]))
            continue
        sign = -1.0 if m["sign"] else 1.0
        parts = m["num"].split(",")
        values.append(sign * float("".join(parts) + (m["exp"] or "")))
        if len(parts) > 1:
            values.append(sign * float(parts[0]))
            values += map(float, parts[1:])
    return values or labels


def _numeric_gold(gold_str: str) -> Tuple[Optional[float], bool]:
    """The number a `numeric` gold stands for, and whether it is also text.

    A gold is a number when it holds exactly one, whatever the unit
    (5 percent, -$1,200, 1.2e6). Any other gold (10-20, 85,90,100, Q3 2025,
    N/A) has no number and is text only; a lone label (Q3) and thousands
    separated by something else than a comma (1 200) are both. (100,200) and
    (1,200) have the same shape, so brackets do not make a list."""
    found = list(_NUMBER_RE.finditer(gold_str))
    as_text = len(found) != 1 or bool(found[0]["label"])
    # Only where a number starts: not in Q3 200, 2e3 400 or 1.200 300.
    starts = {m.start("num") for m in found}
    text = _GOLD_RUN_RE.sub(
        lambda run: re.sub(r"\D", "", run[0]) if run.start() in starts
        and _GOLD_THOUSANDS_RE.fullmatch(run[0]) else run[0], gold_str)
    found = list(_NUMBER_RE.finditer(text))
    if len(found) != 1:
        return None, as_text
    m = found[0]
    if m["label"]:
        values = _numbers(text)
        return (values[0] if len(values) == 1 else None), as_text
    # A gold may space its minus ("- 1,200"); in a reply that is a bullet or a
    # subtraction.
    negative = re.search(
        rf"(?<![A-Za-z\d%]){_MINUS}\D*$", text[:m.start("num")])
    value = float(m["num"] + (m["exp"] or ""))
    return (-value if negative else value), as_text


def _numeric_match(resp: str, gold_str: str) -> bool:
    """Some number in `resp` equals the gold within 1e-4. A gold that is not
    one number passes when the response holds it as a whole token that is not
    part of a longer number."""
    if resp.lower() == gold_str.lower():
        return True
    gold_num, as_text = _numeric_gold(gold_str)
    if as_text and re.search(
            rf"(?<![\w\u2212-])(?<!{_CURRENCY})(?<!\d[.,/:])"
            + re.escape(gold_str) + r"(?!\w|[-.,/:\u2212]\d)",
            resp, re.IGNORECASE):
        return True
    return gold_num is not None and any(
        abs(n - gold_num) < 1e-4 for n in _numbers(resp))


def _contains_match(resp: str, gold_str: str) -> bool:
    """The gold as a whole token of the response, case-insensitively: no letter, digit or
    underscore right before or after it (so `Au` is not found in `because`, nor `4` in `14`)."""
    return re.search(r"(?<!\w)" + re.escape(gold_str) + r"(?!\w)", resp,
                     re.IGNORECASE) is not None


def _mc_match(resp: str, gold_str: str) -> bool:
    if not (len(gold_str) == 1 and gold_str.isalpha()):
        return False
    from .extraction_common import last_mc_letter
    picked = last_mc_letter(resp, letters="ABCDEFGHIJ")
    return bool(picked) and picked.lower() == gold_str.lower()


def _eval_custom_jsonl(response_text: str, gold_answer: Any) -> bool:
    """Score one row with the strategy the row declares in `eval_type`.

    Every strategy used to be tried on every row and any hit passed, so a row marked
    `"eval_type": "exact"` still passed on a substring. `contains` matches the gold as a whole
    token (_contains_match), so a short gold such as `4` or `Au` is not matched inside `14` or
    `because`.
    """
    eval_type = "contains"
    if isinstance(gold_answer, dict) and _ET_KEY in gold_answer:
        eval_type = str(gold_answer.get(_ET_KEY) or "contains").lower().strip()
        gold_answer = gold_answer.get("gold")

    if not response_text or gold_answer is None:
        return False
    resp = response_text.strip()
    gold_str = str(gold_answer).strip()
    if not gold_str:
        return False

    if eval_type == "exact":
        return resp.lower() == gold_str.lower()
    if eval_type == "numeric":
        return _numeric_match(resp, gold_str)
    if eval_type in ("multiple_choice",) + _MC_ALIASES:
        return _mc_match(resp, gold_str)

    # Default `contains`: exact, then the gold as a whole token, then the type-appropriate check.
    if resp.lower() == gold_str.lower() or _contains_match(resp, gold_str):
        return True
    if _mc_match(resp, gold_str):
        return True
    # Only for a gold that is a number: the digits of "$2.5 million" or "Q3"
    # alone passed "$2.5 billion" and "in Q2, when 3 deals closed".
    if _NUMERIC_GOLD_RE.fullmatch(gold_str) is None:
        return False
    return _numeric_match(resp, gold_str)


def run_custom_jsonl(
    jsonl_path: Union[str, Path],
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run native evaluation on a user-provided JSONL benchmark file."""
    path = Path(jsonl_path)
    eval_name = path.stem.lower()
    samples = _load_custom_jsonl_samples(path, limit=kwargs.get("limit"))

    limit_plan = base_suite_plan(eval_name, samples, kwargs.get("limit"), run_attempts(kwargs))
    result = run_eval_suite(
        eval_name=eval_name,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=samples,
        eval_fn=_eval_custom_jsonl,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
    )
    result["eval_limit_plan"] = limit_plan
    result["metric"] = "accuracy"
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = (
        "user-supplied custom JSONL dataset (no public leaderboard)"
    )
    return result
