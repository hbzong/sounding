# SPDX-License-Identifier: Apache-2.0
"""Parser for ROMS standard input scripts (``ocean.in``, ``roms_*.in``, ``s4dvar.in``, ...).

Syntax, as read by ROMS (``ROMS/Utility/inp_decode.F``):

- ``KEYWORD = value`` or ``KEYWORD == value`` (``==`` marks per-grid values). Keywords
  may carry an index: ``LBC(isFsur)``, ``INPname(ocean)``.
- ``!`` starts a comment, in column one or after a value.
- A line ending in ``\\`` continues on the next line (a new entry, e.g. the next grid or
  the next forcing field); a line ending in ``|`` continues with another file of the
  *same* entry (input data split in time).
- ``n*value`` repeats a value: ``AKT_BAK == 2*1.0d-6``. Fortran ``d`` exponents and
  ``T``/``F`` logicals.
- Tables: a keyword followed by rows of numbers without ``=`` (``POS =`` in floats
  scripts, ``swim_table =`` in larval behavior scripts). The rows belong to that keyword.

The raw text is never modified; this module only reads it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\([A-Za-z0-9_:, ]+\))?$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
_REPEAT_RE = re.compile(r"^(\d+)\*(\S+)$")
_LOGICALS = {"t": True, ".true.": True, "f": False, ".false.": False}

#: Keywords whose value is free text (kept whole, with its spaces).
TEXT_KEYWORDS = frozenset({"TITLE"})


@dataclass
class Entry:
    """One ``KEYWORD = value`` assignment, possibly spanning several lines."""

    key: str
    plural: bool  # written with "=="
    line: int  # 1-based line of the keyword
    text: str  # value text with continuation marks removed, lines joined by a space
    entries: list[list[str]] = field(default_factory=list)  # "\"-separated, each "|"-joined
    rows: list[list[str]] = field(default_factory=list)  # table rows after the keyword line

    @property
    def tokens(self) -> list[str]:
        return [token for entry in self.entries for token in entry]


@dataclass
class InputScript:
    entries: dict[str, Entry] = field(default_factory=dict)  # last assignment wins
    problems: list[str] = field(default_factory=list)

    def get(self, key: str) -> Entry | None:
        return self.entries.get(key)

    def values(self, key: str) -> list[Any]:
        """Typed values of ``key`` with ``n*value`` expanded; [] if absent."""
        entry = self.entries.get(key)
        return expand(entry.tokens) if entry is not None else []

    def first(self, key: str, default: Any = None) -> Any:
        values = self.values(key)
        return values[0] if values else default

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready ``{keyword: value}``: a scalar for one value, else a list."""
        out: dict[str, Any] = {}
        for key, entry in self.entries.items():
            if entry.rows:
                out[key] = {"value": entry.text, "rows": [expand(row) for row in entry.rows]}
                continue
            if key in TEXT_KEYWORDS:
                out[key] = entry.text
                continue
            values = expand(entry.tokens)
            out[key] = values[0] if len(values) == 1 else values
        return out


def convert(token: str) -> Any:
    """``'1.0d-5'`` -> 1e-05, ``'T'`` -> True, ``'54'`` -> 54, anything else unchanged."""
    lowered = token.lower()
    if lowered in _LOGICALS:
        return _LOGICALS[lowered]
    if _INT_RE.match(token):
        return int(token)
    if _FLOAT_RE.match(token):
        return float(lowered.replace("d", "e"))
    return token


def expand(tokens: list[str]) -> list[Any]:
    out: list[Any] = []
    for token in tokens:
        match = _REPEAT_RE.match(token)
        if match and int(match.group(1)) > 0 and not match.group(2).startswith("*"):
            out += [convert(match.group(2))] * int(match.group(1))
        else:
            out.append(convert(token))
    return out


def _is_table_row(line: str) -> bool:
    return all(isinstance(convert(t), (int, float)) for t in line.split())


def _strip_comment(line: str) -> str:
    cut = line.find("!")
    return (line if cut < 0 else line[:cut]).rstrip()


def parse(text: str) -> InputScript:
    """Parse a ROMS input script. Never raises; odd lines are listed in ``problems``."""
    script = InputScript()
    current: Entry | None = None
    pending: list[str] = []  # tokens of the entry being built
    continued = False
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw)
        if not line.strip():
            continue  # blank and comment lines do not end a continuation
        if not continued:
            key, sep, value = line.partition("=")
            key = key.strip()
            if not sep and current is not None and _is_table_row(line):
                current.rows.append(line.split())
                continue
            if not sep or not _KEY_RE.match(key):
                script.problems.append(f"line {number}: not a KEYWORD = value line")
                current = None
                continue
            plural = value.startswith("=")
            current = Entry(key=key, plural=plural, line=number, text="")
            script.entries[key] = current
            line = value[1:] if plural else value
        assert current is not None
        body = line.strip()
        mark = body[-1:] if body.endswith(("\\", "|")) else ""
        body = body[:-1].rstrip() if mark else body
        current.text = f"{current.text} {body}".strip() if body else current.text
        pending += body.split()
        if mark != "|":  # "\" or end: this entry is complete
            if pending:
                current.entries.append(pending)
            pending = []
        continued = bool(mark)
    if continued and current is not None:
        if pending:
            current.entries.append(pending)
        script.problems.append(f"line {current.line}: {current.key}: continuation at end of file")
    return script
