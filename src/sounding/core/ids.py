# SPDX-License-Identifier: Apache-2.0
"""Run identifiers: ULIDs (time-ordered, 26 Crockford base32 characters)."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def new_ulid(now: datetime | None = None) -> str:
    """A new ULID: 48-bit millisecond timestamp followed by 80 random bits."""
    when = now if now is not None else datetime.now(timezone.utc)
    ms = (when - _EPOCH) // timedelta(milliseconds=1)
    if not 0 <= ms < 1 << 48:
        raise ValueError(f"timestamp out of ULID range: {when!r}")
    value = (ms << 80) | int.from_bytes(os.urandom(10), "big")
    chars = []
    for _ in range(26):
        chars.append(_ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def is_ulid(text: str) -> bool:
    return _ULID_RE.match(text) is not None


def ulid_time(ulid: str) -> datetime:
    """The creation time encoded in a ULID (millisecond precision)."""
    if not is_ulid(ulid):
        raise ValueError(f"not a ULID: {ulid!r}")
    value = 0
    for ch in ulid:
        value = (value << 5) | _ALPHABET.index(ch)
    return _EPOCH + timedelta(milliseconds=value >> 80)
