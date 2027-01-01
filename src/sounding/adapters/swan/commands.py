# SPDX-License-Identifier: Apache-2.0
"""SWAN command file reader (``*.swn`` / ``INPUT``).

Follows the syntax of the SWAN User Manual, appendix B, and SWAN's own reader
(``ocpcre.ftn``):

- ``!`` starts a comment to the end of the line; ``$`` starts a comment that a second
  ``$`` on the same line ends. Neither counts inside a quoted string.
- A line ending in ``&`` or ``_`` continues on the next line.
- Data are separated by blanks or commas; two commas in a row leave an empty field.
- Character data are quoted (``'...'``, ended by the quote or the end of the line);
  numbers are plain. Either may be given by name: ``mxc=40``, ``fname='a.bot'``.
- ``/`` or ``;`` ends a repetition group.
- Keywords match by prefix: SWAN checks only the upper-case part of the keyword in the
  manual (``KEYWIS('COMP')`` accepts ``COMPUTE``, ``COMP``, ``computation``). Commands are
  therefore kept as typed and matched with :meth:`Command.is_`.
- Everything after ``STOP`` is ignored.

A line that starts with data (the title lines after ``PROJECT``) belongs to the
command before it. The reader is lexical only: what each command means is decided
by the adapter, for the few commands it needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

TokenKind = Literal["word", "string", "number", "empty", "end"]

_NUMBER_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")
_SEPARATORS = " \t,';"


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    text: str
    """As written; strings without their quotes, words in their original case."""
    name: str | None = None
    """For data given by name (``mxc=40``): the name, upper-case."""

    @property
    def upper(self) -> str:
        return self.text.upper()

    @property
    def number(self) -> float | None:
        if self.kind != "number":
            return None
        return float(self.text.replace("d", "e").replace("D", "e"))

    def render(self) -> str:
        text = {"string": f"'{self.text}'", "empty": "", "end": "/"}.get(self.kind, self.text)
        return f"{self.name}={text}" if self.name else text


@dataclass
class Command:
    keyword: str
    """The command keyword as typed, upper-case (``BOUNDNEST1``, ``COMP``)."""
    tokens: list[Token]
    line: int
    """Line number (1-based) where the command starts."""

    def is_(self, prefix: str) -> bool:
        """Whether this is the command SWAN recognizes by ``prefix`` (``KEYWIS``)."""
        return self.keyword.startswith(prefix)

    def has(self, prefix: str) -> bool:
        """Whether a keyword starting with ``prefix`` follows the command keyword."""
        return any(t.kind == "word" and t.upper.startswith(prefix) for t in self.tokens)

    def after(self, prefix: str) -> list[Token]:
        """The tokens after the first keyword starting with ``prefix`` (empty if none)."""
        for i, t in enumerate(self.tokens):
            if t.kind == "word" and t.upper.startswith(prefix):
                return self.tokens[i + 1 :]
        return []

    def strings(self) -> list[str]:
        return [t.text for t in self.tokens if t.kind == "string"]

    def render(self) -> str:
        return " ".join([self.keyword, *(t.render() for t in self.tokens)]).rstrip()


@dataclass
class CommandFile:
    commands: list[Command] = field(default_factory=list)
    stopped: bool = False
    """Whether a ``STOP`` command was found (it is required; SWAN reads nothing after)."""

    def find(self, prefix: str) -> list[Command]:
        return [c for c in self.commands if c.is_(prefix)]

    def first(self, prefix: str) -> Command | None:
        found = self.find(prefix)
        return found[0] if found else None


def strip_comments(line: str) -> str:
    out: list[str] = []
    quoted = comment = False
    for ch in line:
        if quoted:
            out.append(ch)
            quoted = ch != "'"
        elif ch == "!":
            break
        elif ch == "$":
            comment = not comment
        elif not comment:
            out.append(ch)
            quoted = ch == "'"
    return "".join(out)


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    pending: tuple[int, str] | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = strip_comments(raw).rstrip()
        start, prefix = pending if pending is not None else (number, "")
        if line.endswith(("&", "_")):
            pending = (start, f"{prefix}{line[:-1]} ")
            continue
        pending = None
        lines.append((start, prefix + line))
    if pending is not None:
        lines.append(pending)
    return lines


def tokenize(line: str) -> list[Token]:
    tokens: list[Token] = []
    name: str | None = None
    commas = 0  # commas since the last datum
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch in " \t":
            i += 1
            continue
        if ch == ",":
            commas += 1
            if commas > 1:
                tokens.append(Token("empty", ""))
            i += 1
            continue
        commas = 0
        if ch == "'":
            end = line.find("'", i + 1)
            end = n if end < 0 else end
            tokens.append(Token("string", line[i + 1 : end], name))
            name = None
            i = end + 1
            continue
        if ch == ";":
            tokens.append(Token("end", ";"))
            i += 1
            continue
        j = i
        while j < n and line[j] not in _SEPARATORS:
            j += 1
        run = line[i:j]
        i = j
        if run == "/":
            tokens.append(Token("end", "/"))
            continue
        key, sep, rest = run.partition("=")
        if not sep and ":" in run and not _NUMBER_RE.match(run):
            key, sep, rest = run.partition(":")
        if sep and key and not _NUMBER_RE.match(key):
            name = key.upper()
            if not rest:
                continue  # the value follows (a quoted string)
            run = rest
        kind: TokenKind = "number" if _NUMBER_RE.match(run) else "word"
        tokens.append(Token(kind, run, name))
        name = None
    return tokens


def parse(text: str) -> CommandFile:
    result = CommandFile()
    for number, line in _logical_lines(text):
        tokens = tokenize(line)
        if not tokens:
            continue
        if tokens[0].kind == "word" and tokens[0].name is None:
            command = Command(tokens[0].upper, tokens[1:], number)
            result.commands.append(command)
            if command.is_("STOP"):
                result.stopped = True
                break
        elif result.commands:
            result.commands[-1].tokens.extend(tokens)  # e.g. the titles after PROJECT
    return result
