# SPDX-License-Identifier: Apache-2.0
"""File fingerprinting.

Only tier 0 (``stat``: size, mtime, inode) is implemented so far. Tier 1 (sampled hash,
NetCDF header) and tier 2 (full hash) come later behind the same functions.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sounding.core.models import Fingerprint

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _mtime(st: os.stat_result) -> datetime:
    return _EPOCH + timedelta(microseconds=st.st_mtime_ns // 1000)


def fingerprint_file(path: Path) -> Fingerprint | None:
    """Tier-0 fingerprint of a regular file, or None if it does not exist.

    Raises ``OSError`` for other failures (e.g. permission denied).
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file():
        return None
    return Fingerprint(
        tier=0, size=st.st_size, mtime=_mtime(st), inode=st.st_ino, captured_at=utc_now()
    )


def fingerprint_fileset(directory: Path, pattern: str) -> tuple[Fingerprint | None, int]:
    """Tier-0 fingerprint of all regular files matching ``pattern`` under ``directory``.

    Returns ``(fingerprint, count)``: total size and latest mtime of the members, or
    ``(None, 0)`` when nothing matches.
    """
    members = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not members:
        return None, 0
    stats = [p.stat() for p in members]
    fp = Fingerprint(
        tier=0,
        size=sum(st.st_size for st in stats),
        mtime=max(_mtime(st) for st in stats),
        captured_at=utc_now(),
    )
    return fp, len(members)
