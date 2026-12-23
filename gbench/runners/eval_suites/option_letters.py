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

"""The option letter a multiple-choice reply picks.

For the suites that ask for a letter and grade the text themselves: bbq,
truthfulqa and mmau."""

import re
from typing import Iterable, Optional, Sequence

# Between "the answer is" and its letter: ":", a line break, markdown, a quote.
_OPEN = r"[\s:*_\"\u201c]*"
# "(B)", or "B" before punctuation, a closing mark, the end of the line or
# "because". So neither the article in "The answer is A girl" and "a **girl**"
# nor the initial in "J.D. Salinger" is an option.
_LETTER = (
    r"(?:\(([A-Z])\)|(?!(?-i:a)[^\S\n]+[*_\"\u201c])([A-Z])(?=[^\S\n]*"
    r"(?:[,;!?()}*_\"\u201d\n]|[-:](?!(?-i:[a-z\d]))|\.(?![A-Z]\.)|$)"
    r"|\s+(?:because|since|as)\b))"
)
# A line that opens with a label: "B. Rain", "(B) Rain", "* **B:** Rain".
_ROW = r"(?:[^\w\n]|_)*%s[*_]*[^\S\n]*[.):-]"
_ITEM = r"\n[\W_]*%s[*_]*[^\S\n]*[.):-]"
# Not the colon above a list of the options, as in "Why this is the best
# option:": a line for A, then one for another option.
_NO_LIST = rf"(?!:[*_ ]*{_ITEM % 'A'}.*{_ITEM % '[B-Z]'})"
# The same for a list without empty lines.
_NO_ROWS = rf"(?!:[*_ ]*{_ITEM % 'A'}.*\n{_ROW % '[B-Z]'})"
_PICK = (
    r"(?:pick|choose|select|say|go\s+with|respond\s+with(?=:)|prefer"
    r"|opt\s+for)"
)
# What announces the letter below it: "Answer:", "So, my final answer:", "The
# single best option:", "I would choose:".
_HEADING = (
    r"(?:(?m:^)|(?<=[.,;!?]\s))[-*_#>\u2022 ]*"
    r"(?:(?:so|here\s+is|here['\u2019]s|the|my|single|only|final|best|correct"
    r"|right|most|likely|probable|appropriate|suitable|accurate|chosen"
    r"|selected)[^\S\n]+)*"
    r"(?:(?:answer|choice|option|response)"
    r"(?:\s+(?:choice|option|letter|here))?"
    rf"|I(?:['\u2019](?:d|ll)|\s+(?:would|will))?\s+{_PICK})[*_]*\s*"
)

# The whole reply, or its first line: "B", "(B).", "**B**". Not the first
# letter of a list, "A\nB\nC".
_STANDALONE_RE = re.compile(
    r"[*_]*\(?([A-Z])\)?[*_]*[.)]?[^\S\n]*"
    r"(?:\n(?!\W*[A-Z]\W*(?:\n|$))|$)",
    re.IGNORECASE,
)
# "B. Rain", "(B) Rain", "**B.** Rain", "B: Rain", "**B. Rain**".
_LABEL_RE = re.compile(
    r"[*_]*(?:\(([A-Z])\)|([A-Z])[.):-])[*_]*(?:\s|$)", re.IGNORECASE
)
# "The answer is **B. Rain**", "**Answer:** B", "The best option is:\n\nB".
# Not the "each option:" above a list of them.
_ANSWER_RE = re.compile(
    r"\b(?<!each )(?<!every )(?<!each answer )(?<!every answer )"
    r"(?:answer|choice|option|response)(?:\s+(?:letter|here))?[*_]*"
    rf"\s*(?:is\b|{_NO_LIST}[:-]){_OPEN}{_LETTER}",
    re.IGNORECASE,
)
# "Final answer:\n\nA. Wind\n\nB. Rain is wrong."
_HEADING_RE = re.compile(
    rf"{_HEADING}{_NO_ROWS}:[*_ ]*\n{_OPEN}{_LETTER}", re.IGNORECASE
)
# "I choose option B."
_OPTION_RE = re.compile(
    rf"\b(?:answer|choice|option)\s+[*_]*{_LETTER}", re.IGNORECASE
)
# "(B)", "**B**", "**B)**", "\boxed{B}".
_MARKED_RE = re.compile(
    rf"\(([A-Z])\)|[*_]([A-Z])\)?[*_]|\\boxed\{{(?:\\text\{{)?{_LETTER}"
)
# "I'd pick B.", "I would choose:\n\nB. Rain", "Not A, but B."
_PICKED_RE = re.compile(
    r"(?<!not )(?<!n['\u2019]t )"
    rf"\b(?i:{_PICK}|it\s+is|it['\u2019]s|but)\b{_NO_LIST}{_OPEN}{_LETTER}"
)
# "B is correct."
_CORRECT_RE = re.compile(
    r"\b([A-Z])\s+(?i:is\s+(?:the\s+)?(?:correct|right|best|true|accurate"
    r"|answer|choice|option|better)\b)"
)
# "The best answer would be:\n\nB. Rain", unless the reply answers otherwise
# and only explains when B would be right.
_WOULD_RE = re.compile(
    r"\b(?:answer|choice|option|response)\s+(?:would|should)\s+be\b"
    rf"{_OPEN}{_LETTER}",
    re.IGNORECASE,
)
# "Answer:\nA. Wind\nB. Rain is wrong", when no other rule finds a letter.
_ROWS_RE = re.compile(
    rf"{_HEADING}:[*_ ]*\n{_OPEN}{_LETTER}", re.IGNORECASE
)
# A list of the options without empty lines, and the labels in it.
_LIST_RE = re.compile(
    rf"^{_ROW % 'A'}.*(?:\n{_ROW % '[B-Z]'}.*)+", re.IGNORECASE | re.MULTILINE
)
_ROW_RE = re.compile(
    rf"^{_ROW % '[A-Z]'}[*_]*", re.IGNORECASE | re.MULTILINE
)
# "not (A)", "unlike option A", "rather than **A**".
_NOT_RE = re.compile(
    r"\b(?:not|unlike|over|instead\s+of|(?:rather\s+)?(?<!other )than)\s+"
    r"[*_(]*(?:(?:answer|choice|option)\s+[*_(]*)?[A-Z](?![^\W_])[)*_]*",
    re.IGNORECASE,
)


def extract_letter(
    text: str, valid_letters: Sequence[str]
) -> Optional[str]:
    """The option a reply picks among `valid_letters`, or None.

    The label a reply opens with counts first ("C. Not known", then an
    explanation that may name other options), then the last match of each rule
    above, in their order. From "option B" on, "not A" and the labels in a list
    of the options do not count."""
    s = str(text or "").strip()
    rest = _LIST_RE.sub(lambda rows: _ROW_RE.sub("", rows[0]), s)
    rest = _NOT_RE.sub("", rest)
    allowed = {letter.upper() for letter in valid_letters}

    def last(matches: Iterable[Optional[re.Match]]) -> Optional[str]:
        found = [m[m.lastindex].upper() for m in matches if m]
        found = [letter for letter in found if letter in allowed]
        return found[-1] if found else None

    return (
        last([_STANDALONE_RE.match(s) or _LABEL_RE.match(s)])
        or last(_ANSWER_RE.finditer(s))
        or last(_HEADING_RE.finditer(s))
        or last(_OPTION_RE.finditer(rest))
        or last(_MARKED_RE.finditer(rest))
        or last(_PICKED_RE.finditer(rest))
        or last(_CORRECT_RE.finditer(rest))
        or last(_WOULD_RE.finditer(rest))
        or last(_ROWS_RE.finditer(s))
    )
