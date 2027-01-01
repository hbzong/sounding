# SPDX-License-Identifier: Apache-2.0
"""Parser for Fortran namelist files (SCHISM ``param.nml``, ``sediment.nml``,
``wwminput.nml``, ...).

Syntax, as read by Fortran ``read(unit, nml=...)``:

- A group starts with ``&NAME`` (or the old ``$NAME``) and ends with ``/``, ``&END`` or
  ``$END``. Text outside groups is ignored.
- ``name = value``; ``name(i) = value`` sets one element of an array; several values
  after one ``=`` fill consecutive elements. Names are case-insensitive.
- Values are separated by commas and/or blanks. ``n*value`` repeats a value, ``n*``
  and an empty field between commas leave elements unchanged.
- ``!`` starts a comment outside quoted strings. Strings use ``'`` or ``"``; a doubled
  quote inside stands for one quote character.
- Logicals: ``.true.``, ``.t.``, ``T``, ``.false.``, ``F`` (and any word starting with
  ``T``/``F`` after an optional dot). Reals may use ``d`` exponents (``4184.d0``).

The result is a plain dict: ``{"GROUP": {"name": value}}`` with group names upper case
and variable names lower case, as SCHISM writes them. Arrays set element by element
become lists when the indices run 1..n, else dicts keyed by the index as written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
_LOGICAL_RE = re.compile(r"^\.?([tTfF])[A-Za-z]*\.?$")
_NAME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_%]*)(?:\(\s*([^)]*)\s*\))?$")
_REPEAT_RE = re.compile(r"^(\d+)\*(.*)$", re.DOTALL)

_SKIP = object()  # a null value: leaves the element unchanged


@dataclass
class Namelist:
    groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def get(self, group: str, name: str, default: Any = None) -> Any:
        return self.groups.get(group.upper(), {}).get(name.lower(), default)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return self.groups


# ------------------------------------------------------------------------ tokens


@dataclass(frozen=True)
class _Tok:
    kind: str  # "word", "str", "=", ",", "/", "group"
    text: str
    line: int


def _tokens(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c in " \t\r\f":
            i += 1
        elif c == "!":
            while i < n and text[i] != "\n":
                i += 1
        elif c in "'\"":
            j, buf = i + 1, []
            while j < n:
                if text[j] == c:
                    if j + 1 < n and text[j + 1] == c:
                        buf.append(c)
                        j += 2
                        continue
                    break
                if text[j] == "\n":
                    line += 1
                buf.append(text[j])
                j += 1
            toks.append(_Tok("str", "".join(buf), line))
            i = j + 1
        elif c in "=,/":
            toks.append(_Tok(c, c, line))
            i += 1
        else:
            j = i
            depth = 0
            while j < n:
                ch = text[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth = max(depth - 1, 0)
                elif (depth == 0 and ch in " \t\r\n\f=,/!'\"") or ch == "\n":
                    break
                j += 1
            word = text[i:j]
            # "n*'text'": a repeat count glued to a quoted string
            if word.endswith("*") and j < n and text[j] in "'\"":
                toks.append(_Tok("word", word, line))
            elif word[0] in "&$":
                toks.append(_Tok("group", word[1:], line))
            else:
                toks.append(_Tok("word", word, line))
            i = j
    return toks


# ------------------------------------------------------------------------ values


def _scalar(tok: _Tok) -> Any:
    if tok.kind == "str":
        return tok.text
    word = tok.text
    if _INT_RE.match(word):
        return int(word)
    if _FLOAT_RE.match(word):
        return float(word.replace("d", "e").replace("D", "e"))
    m = _LOGICAL_RE.match(word)
    if m:
        return m.group(1).lower() == "t"
    return word  # unquoted text (accepted by some compilers)


def _values(toks: list[_Tok]) -> list[Any]:
    """Values of one assignment: tokens between ``=`` and the next name or the end."""
    out: list[Any] = []
    pending_comma = True  # a value may come; two commas in a row mean a null value
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok.kind == ",":
            if pending_comma:
                out.append(_SKIP)
            pending_comma = True
            i += 1
            continue
        pending_comma = False
        m = _REPEAT_RE.match(tok.text) if tok.kind == "word" else None
        if m:
            count, rest = int(m.group(1)), m.group(2)
            if rest:
                value = _scalar(_Tok("word", rest, tok.line))
            elif i + 1 < len(toks) and toks[i + 1].kind == "str":
                i += 1
                value = toks[i].text
            else:
                value = _SKIP
            out.extend([value] * count)
        else:
            out.append(_scalar(tok))
        i += 1
    return out


def _index(text: str) -> int | str:
    text = text.strip()
    return int(text) if _INT_RE.match(text) else text.replace(" ", "")


# ------------------------------------------------------------------------ parser


def parse(text: str) -> Namelist:
    nml = Namelist()
    toks = _tokens(text)
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok.kind != "group" or tok.text.lower() == "end":
            i += 1
            continue
        group = tok.text.upper()
        variables = nml.groups.setdefault(group, {})
        indexed: dict[str, dict[int | str, Any]] = {}
        i += 1
        while i < len(toks):
            tok = toks[i]
            if tok.kind == "/" or (tok.kind == "group" and tok.text.lower() == "end"):
                i += 1
                break
            if tok.kind == "group":  # next group without a terminator
                nml.problems.append(f"line {tok.line}: group {group} not terminated")
                break
            if tok.kind != "word" or i + 1 >= len(toks) or toks[i + 1].kind != "=":
                nml.problems.append(f"line {tok.line}: unexpected {tok.text!r} in {group}")
                i += 1
                continue
            m = _NAME_RE.match(tok.text)
            if m is None:
                nml.problems.append(f"line {tok.line}: bad name {tok.text!r}")
            i += 2
            start = i
            while i < len(toks):
                t = toks[i]
                if t.kind in ("/", "group", "="):
                    break
                if (
                    t.kind == "word"
                    and i + 1 < len(toks)
                    and toks[i + 1].kind == "="
                    and _NAME_RE.match(t.text)
                ):
                    break
                i += 1
            if m is None:
                continue
            name, index = m.group(1).lower(), m.group(2)
            values = _values(toks[start:i])
            if index is None:
                kept = [v for v in values if v is not _SKIP]
                if kept:
                    indexed.pop(name, None)
                    variables[name] = kept[0] if len(kept) == 1 else kept
                continue
            first = _index(index)
            slot = indexed.setdefault(name, {})
            for k, value in enumerate(values):
                key: int | str = first + k if isinstance(first, int) else first
                if value is not _SKIP:
                    slot[key] = value
                if not isinstance(first, int):
                    break
            variables[name] = _array(slot)
    return nml


def _array(slot: dict[int | str, Any]) -> Any:
    keys = list(slot)
    if all(isinstance(k, int) for k in keys) and sorted(keys) == list(range(1, len(keys) + 1)):
        return [slot[k] for k in range(1, len(keys) + 1)]
    return {
        str(k): slot[k]
        for k in sorted(slot, key=lambda k: (0, k, "") if isinstance(k, int) else (1, 0, k))
    }
