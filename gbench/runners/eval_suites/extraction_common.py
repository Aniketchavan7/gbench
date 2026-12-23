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

"""Shared answer-extraction helpers.

Several suites decided correctness by scanning the whole response for a token: the first
option letter, a bare "yes" anywhere, the last number. Those read the model's *reasoning*
rather than its *answer*, so a response that argues its way to the right conclusion can be
scored wrong and vice-versa.

The rule implemented here: prefer an explicitly anchored answer ("Answer:", "Final
Answer:", \\boxed{}), fall back to the LAST candidate (the conclusion, not the first
thought), and refuse to guess when the response asserts both or neither.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence, Tuple

_ANCHORS = (
    r"(?i)final\s*answer\s*[:=]\s*",
    r"(?i)\banswer\s*[:=]\s*",
    r"(?i)\b(?:the\s+)?(?:answer|choice|option)\s+is\s+",
)


def anchored_span(text: str) -> Optional[str]:
    """Text following the LAST explicit answer anchor, by textual position.

    Precedence is where the anchor sits in the text, not which pattern matched it. The old
    code looped patterns outer-most and overwrote on every match, so the *weakest* phrasing
    ("... the answer is X", last in ``_ANCHORS``) always won even when a stronger "Final
    Answer:" appeared later in the response -- e.g. "the answer is 42. Final Answer: 7"
    returned "42". We now keep the tail of the match with the greatest end position; ties
    (the "Answer:" embedded inside "Final Answer:") break toward the stronger/earlier
    pattern via ``-idx``.
    """
    text = text or ""
    best = None
    best_key = None  # (end_position, -pattern_index); larger wins
    for idx, pat in enumerate(_ANCHORS):
        for m in re.finditer(pat, text):
            tail = text[m.end():].strip()
            if not tail:
                continue
            key = (m.end(), -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = tail.split("\n")[0].strip()
    return best


_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")


def _is_escaped(text: str, idx: int) -> bool:
    bs = 0
    k = idx - 1
    while k >= 0 and text[k] == "\\":
        bs += 1
        k -= 1
    return (bs % 2) == 1


def boxed_values(text: str) -> Sequence[str]:
    """Return non-empty contents of balanced ``\\boxed{...}`` in *text*."""
    if not text or "\\boxed" not in text:
        return []
    boxed_braces = {
        m.end() - 1
        for m in _BOXED_OPEN_RE.finditer(text)
        if not _is_escaped(text, m.start())
    }
    if not boxed_braces:
        return []
    found: list[Tuple[int, str]] = []
    stack: list[Tuple[int, bool]] = []
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            stack.append((idx, idx in boxed_braces))
        elif ch == "}" and stack:
            open_idx, is_boxed = stack.pop()
            if is_boxed:
                val = text[open_idx + 1 : idx].strip()
                if val:
                    found.append((open_idx, val))
    found.sort(key=lambda item: item[0])
    return [val for _, val in found]


# Around a standalone letter: "I'd", "it's" and the initials of "e.g.", "a.m.".
_INSIDE_BEFORE_RE = re.compile(r"\w['\u2019]$|\b[A-Za-z]\.$")
_INSIDE_AFTER_RE = re.compile(r"['\u2019]\w|\.[a-z]\b")
# (A), **A**, "A": marked on both sides.
_MARK_OPEN_RE = re.compile(r"[(\[{*\"'`]$")
_MARK_CLOSE_RE = re.compile(r"[)\]}*\"'`]")
# What follows an "A" or an "I" that names an option. The pronoun takes a comma
# and most verbs, so "I" is held to fewer.
_AFTER_OPTION_A_RE = re.compile(
    r"[*\"'`]*\s*(?:$|\n|[.,;:!?)\]}]|-\s|\([A-Z0-9]"
    r"|(?i:is|was|because|since|and|or|would|has|does|looks|seems|makes"
    r"|(?:best\s+)?(?:fits|matches|describes|explains|represents|reflects))"
    r"\b(?!-))"
)
_AFTER_OPTION_I_RE = re.compile(
    r"[*\"'`]*\s*(?:$|\n|[.;:!?)\]}]|(?:is|because|since)\b)"
)


# "not C", "rather than C": an option the reply sets aside.
_SET_ASIDE_RE = re.compile(
    r"\b(?:not|nor|or|and|than|unlike)\s+(?:option\s+)?[(*\"'`]*$", re.IGNORECASE)


def _names_an_option(text: str, start: int) -> bool:
    """Whether the standalone letter at `start` names an option.

    It does not when it is a word (the article "a", the pronoun "I") or part of
    one (the "d" of "I'd", the letters of "e.g.").
    """
    # A few characters each side decide it; slicing the whole text for every
    # letter is quadratic on a long reply.
    letter = text[start]
    before = text[max(0, start - 20):start]
    after = text[start + 1:start + 31]
    if _INSIDE_BEFORE_RE.search(before) or _INSIDE_AFTER_RE.match(after):
        return False
    if letter not in "AaIi":
        return True
    if _MARK_OPEN_RE.search(before) and _MARK_CLOSE_RE.match(after):
        return True
    if letter in "Ii":
        return _AFTER_OPTION_I_RE.match(after) is not None
    if _AFTER_OPTION_A_RE.match(after):
        return True
    # Inside a sentence the article is lower case, so "I pick A every time"
    # names the option.
    return (letter == "A"
            and re.search(r"[a-z,][ \t]+$", before) is not None
            and re.match(r"\s+[a-z]", after) is not None)


def _moves_on(text: str, opened: str,
              found: Sequence[Tuple[int, str]]) -> bool:
    """Whether a reply that opens with the label `opened` goes on to answer.

    It does when the opening label starts a walk through the options (the next
    label is the next letter) or when the reply ends on another letter.
    """
    end, last = found[-1]
    if (last != opened and not re.search(r"\w", text[end + 1:])
            and not _SET_ASIDE_RE.search(text[max(0, end - 30):end])):
        return True
    for pos, letter in found:
        if (letter != opened
                and re.search(r"(?:^|[\n.!?;:])[\s*#>(-]*$",
                              text[max(0, pos - 20):pos])
                and re.match(r"\**[.):]\**\s+\S", text[pos + 1:pos + 21])):
            return ord(letter) == ord(opened) + 1
    return False


def last_mc_letter(text: str, letters: str = "ABCD") -> Optional[str]:
    """The model's chosen multiple-choice letter, upper-cased.

    Order: \\boxed{X} -> the last explicit anchor followed by a letter -> a
    label that opens the reply ("B. Mars"), unless the reply moves on from it
    (_moves_on) -> the LAST standalone letter. Taking the FIRST standalone letter
    matched the leading "A" of an ordinary sentence; upper-casing the reply
    first made every later "a" and "I" an option too (_names_an_option).
    """
    if not text:
        return None
    cls = f"[{letters.upper()}{letters.lower()}]"

    boxed = re.findall(
        r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?"
        rf"\(?({cls})\)?\.?\s*\}}", text)
    if boxed:
        return str(boxed[-1]).upper()

    stated = re.compile(
        r"[\s*\"'`$\\(\[{]*(?:(?i:option|choice|letter)\s+)?"
        rf"[*\"'`(\[]*({cls})(?!\w)")
    ends = {m.end() for pat in _ANCHORS for m in re.finditer(pat, text)}
    for end in sorted(ends, reverse=True):
        m = stated.match(text, end)
        if m and _names_an_option(text, m.start(1)):
            return m.group(1).upper()

    found = [(m.start(), m.group().upper())
             for m in re.finditer(rf"\b{cls}\b", text)
             if _names_an_option(text, m.start())]
    if not found:
        return None
    label = re.match(
        rf"[\s*#>]*(?:\(({cls})\)|({cls})\**[.)]|\*\*({cls})\*\*"
        rf"|({cls})(?=\s*(?:\n|$)))"
        r"[*.]*(?=\s*(?:\n|$)|\s+[^a-z\s])", text)
    if label:
        opened = next(g for g in label.groups() if g).upper()
        if not _moves_on(text, opened, found):
            return opened
    return found[-1][1]


def final_number(text: str) -> Optional[str]:
    """The model's stated numeric answer: anchored/boxed first, else the last number."""
    if not text:
        return None

    def _num(s: str) -> Optional[str]:
        m = re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", ""))
        return m[0] if m else None

    for b in reversed(boxed_values(text)):
        n = _num(b)
        if n is not None:
            return n
    span = anchored_span(text)
    if span:
        n = _num(span)
        if n is not None:
            return n
    allnum = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return allnum[-1] if allnum else None


def binary_verdict(text: str,
                   positive: Sequence[str] = ("yes", "true", "valid", "correct"),
                   negative: Sequence[str] = ("no", "false", "invalid", "incorrect")) -> Optional[bool]:
    """Resolve a yes/no verdict, or None when the response is ambiguous.

    Scanning for `\\b(yes|true|valid)\\b` anywhere marked "No, this is not valid" as YES,
    because it never checked whether the opposite verdict was also present. Here an
    anchored verdict wins; otherwise the LAST verdict word decides, and a response with
    neither returns None (the caller must not guess).
    """
    if not text:
        return None
    t = text.lower()
    pos = "|".join(re.escape(p) for p in positive)
    neg = "|".join(re.escape(n) for n in negative)

    span = anchored_span(t)
    if span:
        m = re.match(rf"\W*\b({pos}|{neg})\b", span)
        if m:
            return m.group(1) in positive

    # A verdict word can be negated ("this is not valid"), so a bare token scan is not
    # enough: flip the polarity when a negation immediately precedes it.
    neg_prefix = re.compile(r"(?:\bnot\b|n't\b|\bno\b|\bnever\b|\bisn't\b|\bcannot\b)\s+(?:\w+\s+){0,2}$")

    def _polarity(match: "re.Match") -> bool:
        word = match.group(1)
        base = word in positive
        preceding = t[max(0, match.start() - 40):match.start()]
        if neg_prefix.search(preceding):
            return not base
        return base

    hits = list(re.finditer(rf"\b({pos}|{neg})\b", t))
    if not hits:
        return None
    return _polarity(hits[-1])
