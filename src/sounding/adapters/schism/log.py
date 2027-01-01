# SPDX-License-Identifier: Apache-2.0
"""Parsers for SCHISM's logs.

Written against real logs (``tests/fixtures/schism/logs/``, SCHISM master built with
CMake). Two sources, no dependence on timing (the same code serves live and replayed
logs):

``outputs/mirror.out`` (rank 0's progress log, ``MirrorParser``):

- ``done solver; etatot= X ; average |eta|= Y`` then ``TIME STEP= N;  TIME= T`` ->
  metrics ``eta_abs_sum`` and ``eta_abs_mean`` at step N, model time T seconds. Without
  a solver line (or with values that do not parse) the step still yields
  ``model_time_s`` so progress is visible.
- ``Global Grid Size (ne,np,ns,nvrt): ...`` -> ``schism.grid`` event.
- ``hot start written N T ...`` -> ``schism.hotstart`` event (step, model time).
- ``hot start at time= T N`` (a restart read ``hotstart.nc``) -> ``schism.restart``
  event (the step and model time it continues from).
- ``Run completed successfully at ...`` -> ``finished`` event.

stdout / stderr (``ConsoleParser``):

- ``N: ABORT: message`` (``parallel_abort``, printed by every rank) -> one ``fatal``
  event per distinct message; ``N: MPI ERROR: ...`` likewise.
- ``Fortran runtime error: ...`` with the ``At line L of file F`` line before it ->
  ``fatal`` event (``source`` is ``file:line``).
"""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

from sounding.core.models import Event, Metric

_STEP_RE = re.compile(r"^\s*TIME STEP=\s*(\d+);\s*TIME=\s*(\S+)\s*$")
_SOLVER_RE = re.compile(r"done solver;\s*etatot=\s*(\S+)\s*;\s*average \|eta\|=\s*(\S+)")
_GRID_RE = re.compile(r"Global Grid Size \(ne,np,ns,nvrt\):\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")
_HOTSTART_RE = re.compile(r"^\s*hot start written\s+(\d+)\s+(\S+)")
_RESTART_RE = re.compile(r"^\s*hot start at time=\s*(\S+)\s+(\d+)\s*$")
_DONE_RE = re.compile(r"Run completed successfully at\s*(.*?)\s*$")
_ABORT_RE = re.compile(r"^\s*(\d+):\s*(ABORT|MPI ERROR):\s*(.*?)\s*$")
_AT_LINE_RE = re.compile(r"^At line (\d+) of file (.+?)(?: \(unit = .*\))?\s*$")
_RUNTIME_RE = re.compile(r"^Fortran runtime error:\s*(.*?)\s*$")


def _number(token: str) -> float | None:
    """A Fortran-printed real; NaN/Infinity map to float specials, garbage to None."""
    lowered = token.lower()
    if lowered == "nan":
        return math.nan
    if lowered in ("infinity", "+infinity", "inf"):
        return math.inf
    if lowered in ("-infinity", "-inf"):
        return -math.inf
    try:
        return float(lowered.replace("d", "e"))
    except ValueError:
        return None


class MirrorParser:
    """``outputs/mirror.out``."""

    def __init__(self) -> None:
        self._solver: tuple[float | None, float | None] | None = None

    def feed(self, line: str) -> list[Metric | Event]:
        m = _SOLVER_RE.search(line)
        if m:
            self._solver = (_number(m.group(1)), _number(m.group(2)))
            return []
        m = _STEP_RE.match(line)
        if m:
            return self._step(int(m.group(1)), _number(m.group(2)))
        m = _GRID_RE.search(line)
        if m:
            ne, np_, ns, nvrt = (int(g) for g in m.groups())
            return [
                Event(
                    type="schism.grid",
                    data={"elements": ne, "nodes": np_, "sides": ns, "levels": nvrt},
                )
            ]
        m = _HOTSTART_RE.match(line)
        if m:
            return [
                Event(
                    type="schism.hotstart",
                    step=int(m.group(1)),
                    model_time_s=_number(m.group(2)),
                )
            ]
        m = _RESTART_RE.match(line)
        if m:
            return [
                Event(
                    type="schism.restart",
                    step=int(m.group(2)),
                    model_time_s=_number(m.group(1)),
                )
            ]
        m = _DONE_RE.search(line)
        if m:
            return [Event(type="finished", message=line.strip())]
        return []

    def _step(self, step: int, time: float | None) -> list[Metric | Event]:
        if time is not None and not math.isfinite(time):
            time = None
        solver, self._solver = self._solver, None
        common = {"step": step, "model_time_s": time}
        out: list[Metric | Event] = []
        if solver is not None:
            for name, value in zip(("eta_abs_sum", "eta_abs_mean"), solver, strict=True):
                if value is not None:
                    out.append(Metric(name=name, value=value, **common))  # type: ignore[arg-type]
        if not out and time is not None:
            out.append(Metric(name="model_time_s", value=time, step=step, model_time_s=time))
        return out

    def close(self) -> list[Metric | Event]:
        return []


class ConsoleParser:
    """stdout and stderr: aborts and Fortran runtime errors."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._at: tuple[int, str] | None = None

    def feed(self, line: str) -> list[Metric | Event]:
        m = _ABORT_RE.match(line)
        if m:
            rank, kind, message = int(m.group(1)), m.group(2), m.group(3)
            if kind == "MPI ERROR":
                message = f"MPI ERROR: {message}"
            return self._fatal(message, {"rank": rank})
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

    def _fatal(self, message: str, data: dict[str, object]) -> list[Metric | Event]:
        if message in self._seen:  # every rank prints the same abort
            return []
        self._seen.add(message)
        return [Event(type="fatal", message=message, data=data or None)]

    def close(self) -> list[Metric | Event]:
        return []
