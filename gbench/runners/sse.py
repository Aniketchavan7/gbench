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

"""One reader for the Server-Sent Events an OpenAI-compatible endpoint streams.

Both perf measurement paths read the same wire format, and a disagreement between
them is a benchmark that reports a different number for the same server. The space
after the colon is optional in the SSE grammar, so `data: [DONE]` and `data:[DONE]`
are the same event; servers differ on which they send. Everything that reads a
stream goes through here so the paths cannot drift apart.
"""
from typing import Optional

#: The end-of-stream marker. Only a payload that is exactly this ends the stream: a
#: content chunk whose text happens to be "[DONE]" is a token, not the terminator.
DONE = "[DONE]"


def data_payload(line: str) -> Optional[str]:
    """The payload of one SSE line, or None when the line carries no event payload.

    Accepts `data:` with or without the space after the colon, and returns None for
    blank payloads, comment lines and every other field, so callers only ever see
    something worth parsing as JSON.
    """
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    return payload or None


def is_done(payload: Optional[str]) -> bool:
    """True only for the end-of-stream marker."""
    return payload == DONE
