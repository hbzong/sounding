# SPDX-License-Identifier: Apache-2.0
"""SWAN log parsers, written against real SWAN 41.51 output (``tests/fixtures/swan``).

``PRINT`` holds the header (``VERSION NUMBER 41.51AB``), an echo of every command line,
the iteration reports and every message (``msgerr`` in ``ocpmix.ftn``)::

     ** Error            : <message>
     ** No continuation of computation because of error level:  2

An ``Error`` or ``Severe error`` stops SWAN only if it is above ``[maxerr]`` (``SET``,
default 1): then "No continuation of computation" (error during the computation) or
"No start of computation" (error in the commands) follows. After "No start" SWAN still
reads the remaining commands, echoes ``STOP``, writes ``norm_end`` and exits 0, so
neither means success after an error. A ``Terminating error`` always stops SWAN, without
such a line. Otherwise the ``STOP`` echo marks a normal end.

Stationary runs report the convergence of each iteration::

     iteration    2; sweep 1          (unstructured grids: "iteration    2")
     accuracy OK in   7.65 % of wet grid points ( 99.50 % required)

Nonstationary runs also report the time level after each step
(``Time of computation ->  19821014.212000      in sec:      76800.``; the seconds are
counted from midnight of the first day, so the parser computes its own from the
simulation start).
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import PurePosixPath

from sounding.adapters.base import Event, Metric
from sounding.adapters.swan.commands import Token, strip_comments
from sounding.adapters.swan.model import parse_time

_VERSION_RE = re.compile(r"^\s*VERSION NUMBER\s+(\S+)")
_ITERATION_RE = re.compile(r"^\s*iteration\s+(\d+)\s*(?:;\s*sweep\s+\d+)?\s*$")
_ACCURACY_RE = re.compile(
    r"^\s*accuracy OK in\s+([-+\d.eE]+)\s*% of wet grid points\s*\(\s*([-+\d.eE]+)\s*% required\)"
)
_TIME_RE = re.compile(r"^\s*Time of computation\s*->\s*(\S+)\s+in sec:\s*([-+\d.eE]+)")
#: msgerr levels; a few messages come from other writers in capitals (``** WARNING :``)
_MESSAGE_RE = re.compile(
    r"^\s*\*\* (Warning|Error|Severe error|Terminating error)\s*:\s*(.*?)\s*$", re.IGNORECASE
)
#: SWAN stops computing: errors while reading commands ("No start of computation",
#: after which it still reads on to STOP) or during the computation ("No continuation")
_NO_COMPUTATION_RE = re.compile(
    r"^\s*\*\* No (start|continuation) of computation because of error level"
)

# stdout / stderr
_SWANRUN_RE = re.compile(r"^\s*(file \S+ does not exist|\*\*\*ERROR: .*?)\s*!?\s*$")  # bin/swanrun
_AT_LINE_RE = re.compile(r"^At line (\d+) of file (.+?)\s*(\(unit = \d+.*)?$")
_RUNTIME_RE = re.compile(r"^Fortran runtime error: (.*)$")
# Open MPI: SWAN calls MPI_ABORT after a terminating error; the ranks may die before
# their PRINT / Errfile buffers are written, so this notice may be all that is left
_MPI_ABORT_RE = re.compile(r"^MPI_ABORT was invoked on rank (\d+)")
_MPI_ERRORCODE_RE = re.compile(r"^\s*Errorcode:\s*(-?\d+)")


class PrintParser:
    """The ``PRINT`` file: version, convergence per iteration, model time, errors."""

    def __init__(self, start: datetime | None = None) -> None:
        self._start = start
        self._iteration: int | None = None
        self._step = 0
        self._model_time: float | None = None
        self._errors: list[tuple[str, str]] = []
        self._reported: set[tuple[str, str]] = set()
        self._fatal = False

    def feed(self, line: str) -> list[Metric | Event]:
        m = _ITERATION_RE.match(line)
        if m:
            self._iteration = int(m.group(1))
            return []
        m = _ACCURACY_RE.match(line)
        if m:
            value = float(m.group(1))
            return [
                Metric(
                    name="accuracy_pct",
                    value=value,
                    step=self._step or None,
                    iteration=self._iteration,
                    model_time_s=self._model_time,
                )
            ]
        m = _TIME_RE.match(line)
        if m:
            return self._time(m.group(1), float(m.group(2)))
        m = _MESSAGE_RE.match(line)
        if m:
            level, message = m.group(1).capitalize(), m.group(2)
            if level == "Terminating error":
                return self._stop(message, level)
            if (level, message) in self._reported:
                return []  # SWAN may repeat a message every step
            self._reported.add((level, message))
            if level == "Warning":
                return [Event(type="warning", message=message, step=self._step or None)]
            self._errors.append((level, message))
            # stops the run only if above [maxerr]: then "No continuation" follows
            return [
                Event(type="error", message=message, step=self._step or None, data={"level": level})
            ]
        if _NO_COMPUTATION_RE.match(line):
            level, message = self._errors[0] if self._errors else ("Error", line.strip(" *"))
            return self._stop(message, level)
        m = _VERSION_RE.match(line)
        if m:
            return [Event(type="swan.header", data={"version": m.group(1)})]
        if strip_comments(line).strip().upper() in ("STOP", "STOP;") and not self._fatal:
            return [Event(type="finished")]
        return []

    def _time(self, text: str, seconds: float) -> list[Metric | Event]:
        self._step += 1
        self._iteration = None
        when = parse_time(Token("number", text))
        if when is not None and self._start is not None:
            self._model_time = (when - self._start).total_seconds()
        else:
            self._model_time = seconds
        return [
            Metric(
                name="model_time_s",
                value=self._model_time,
                step=self._step,
                model_time_s=self._model_time,
            )
        ]

    def _stop(self, message: str, level: str) -> list[Metric | Event]:
        if self._fatal:
            return []
        self._fatal = True
        data: dict[str, object] = {"level": level}
        if self._step:
            data["step"] = self._step
        return [
            Event(
                type="fatal",
                message=message,
                step=self._step or None,
                model_time_s=self._model_time,
                data=data,
            )
        ]

    def close(self) -> list[Metric | Event]:
        return []


class ConsoleParser:
    """stdout and stderr: swanrun's errors and Fortran runtime errors."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._at: tuple[int, str] | None = None
        self._abort_rank: int | None = None

    def feed(self, line: str) -> list[Metric | Event]:
        m = _MPI_ABORT_RE.match(line)
        if m:
            self._abort_rank = int(m.group(1))
            return []
        m = _MPI_ERRORCODE_RE.match(line)
        if m and self._abort_rank is not None:
            return self._abort(int(m.group(1)))
        m = _SWANRUN_RE.match(line)
        if m:
            return self._fatal(m.group(1).replace("***ERROR: ", ""), {"source": "swanrun"})
        m = _AT_LINE_RE.match(line)
        if m:
            self._at = (int(m.group(1)), m.group(2))
            return []
        m = _RUNTIME_RE.match(line)
        if m:
            data: dict[str, object] = {}
            if self._at is not None:
                lineno, path = self._at
                data["source"] = f"{PurePosixPath(path).name}:{lineno}"
            self._at = None
            return self._fatal(f"Fortran runtime error: {m.group(1)}", data)
        return []

    def _abort(self, code: int | None) -> list[Metric | Event]:
        rank, self._abort_rank = self._abort_rank, None
        data: dict[str, object] = {"rank": rank, "source": "MPI_ABORT"}
        if code is not None:
            data["errorcode"] = code
        # an error, not fatal: the exit code already fails the run, and SWAN's own
        # message (PRINT, Errfile), when it survived, should be the one recorded
        return [Event(type="error", message=f"MPI_ABORT on rank {rank}", data=data)]

    def _fatal(self, message: str, data: dict[str, object]) -> list[Metric | Event]:
        if message in self._seen:  # every MPI rank prints the same
            return []
        self._seen.add(message)
        return [Event(type="fatal", message=message, data=data or None)]

    def close(self) -> list[Metric | Event]:
        return self._abort(None) if self._abort_rank is not None else []
