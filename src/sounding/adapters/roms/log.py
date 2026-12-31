# SPDX-License-Identifier: Apache-2.0
"""Parser for ROMS standard output.

Written against real logs (``tests/fixtures/roms/logs/``, ROMS 4.3 git era). What it
extracts, line by line, with no dependence on timing (the same code serves live and
replayed logs):

- **Header** -> one ``roms.header`` event when the "Activated C-preprocessing Options"
  block ends (or at close): ROMS version, git/svn URL and revision, compiler, header
  file, per-grid resolution, parallel nodes/threads, tiling, output file names, and the
  activated CPP options (``!OPTION`` lines are *deactivated* and left out).
- **Energy table** (``TIME-STEP YYYY-MM-DD hh:mm:ss.ss KINETIC_ENRG ...``) -> metrics
  ``kinetic_energy``, ``potential_energy``, ``total_energy``, ``net_volume`` and, from
  the line below each step, ``courant_u``, ``courant_v``, ``courant_w``, ``max_speed``.
  NaN values are kept as non-finite metrics: they mark the blow-up step.
- ``Blowing-up`` -> ``blowup`` event (step, model time, the ``REASON:`` line).
- ``Found Error: N`` (N != 1, which is a blow-up) -> ``fatal`` event with the first
  explanatory line ROMS prints, the exit flag and the source location.
- ``DEF_*_NF90 - creating ... file, Grid NN: name`` -> ``file_create`` events.
- The elapsed CPU time profile -> ``timing`` event (seconds per region, per grid).
- ``ROMS: DONE`` -> ``finished`` event (a normal end, for logs without an exit code);
  the wall-clock line -> ``roms.wall_clock``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from sounding.core.models import Event, Metric

_VERSION_RE = re.compile(r"ROMS version\s+(\S+)")
_HEADER_FIELDS = {
    "GIT Root URL": "repository",
    "SVN Root URL": "repository",
    "GIT Revision": "revision",
    "SVN Revision": "revision",
    "Compiler system": "compiler",
    "Compiler command": "compiler_command",
    "Compiler flags": "compiler_flags",
    "Header file": "header_file",
    "Operating system": "os",
    "CPU/hardware": "cpu",
}
_FIELD_RE = re.compile(r"^\s*([A-Za-z/ ]+?)\s*:\s*(.*?)\s*$")
_RESOLUTION_RE = re.compile(
    r"Resolution, Grid\s+(\d+):\s*(\d+)x(\d+)x(\d+),\s*Parallel\s+(Nodes|Threads):\s*(\d+),"
    r"\s*Tiling:\s*(\d+)x(\d+)"
)
_OUTPUT_FILE_RE = re.compile(r"^\s*Output\s+(.+?)\s+File:\s+(\S+)\s*$")
_CPP_START = "Activated C-preprocessing Options:"
_CPP_RE = re.compile(r"^\s(!?)([A-Za-z][A-Za-z0-9_]*)(\s{2,}.*)?$")
_TABLE_HEADER_RE = re.compile(r"KINETIC_ENRG\s+POTEN_ENRG\s+TOTAL_ENRG\s+NET_VOLUME")
_NUM = r"(\S+)"
_STEP_RE = re.compile(
    r"^\s*(\d+)\s+(\d{4,}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)"
    rf"\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}(?:\s+(\d+))?\s*$"
)
_CFL_RE = re.compile(rf"^\s*\((\d+),(\d+),(\d+)\)\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s*$")
_FOUND_ERROR_RE = re.compile(r"Found Error:\s*(\d+)\s+Line:\s*(\d+)\s+Source:\s*(.+?)\s*$")
_CREATE_RE = re.compile(r"^\s*DEF_\w+\s+-\s+creating\s+(.+?)\s+file,\s+Grid\s+(\d+):\s+(\S+)\s*$")
_PROFILE_START_RE = re.compile(r"elapsed CPU time profile, Grid:\s*(\d+)")
_PROFILE_LINE_RE = re.compile(r"^\s*(\S.*?)\s*\.{3,}\s+([0-9.]+)\s+\(\s*[0-9.]+\s*%\)\s*$")
_WALL_RE = re.compile(r"ROMS: Wall-Clock Time\s*=\s*(\d+)\s+(\d+):(\d+):(\d+)")

_TABLE_METRICS = ("kinetic_energy", "potential_energy", "total_energy", "net_volume")
_CFL_METRICS = ("courant_u", "courant_v", "courant_w", "max_speed")


def _number(token: str) -> float | None:
    """A Fortran-printed number; NaN/Infinity map to float specials, garbage to None."""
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
        return None  # e.g. "**********" (field overflow)


class RomsLogParser:
    """Stateful, line-by-line parser of one ROMS stdout stream."""

    def __init__(self, time_ref: datetime | None = None) -> None:
        self.time_ref = time_ref
        self.header: dict[str, Any] = {}
        self._cpp: list[str] = []
        self._in_cpp = False
        self._header_sent = False
        self._in_table = False
        self._step: int | None = None
        self._model_time_s: float | None = None
        self._grid: int | None = None
        self._blowup: Event | None = None
        self._blowup_sent = False
        self._fatal: Event | None = None
        self._fatal_sent = False
        self._profile_grid: int | None = None
        self._profile: dict[str, float] = {}

    # -- public --------------------------------------------------------------

    def feed(self, line: str) -> list[Metric | Event]:
        out: list[Metric | Event] = []
        if self._in_cpp:
            if self._cpp_line(line):
                return out
            out += self._send_header()
        if not self._header_sent:
            self._header_line(line)
            if _CPP_START in line:
                self._in_cpp = True
                return out
        out += self._table_line(line)
        out += self._event_line(line)
        return out

    def close(self) -> list[Metric | Event]:
        out: list[Metric | Event] = []
        out += self._send_header()
        out += self._send_blowup()
        out += self._send_fatal()
        out += self._send_profile()
        return out

    # -- header --------------------------------------------------------------

    def _header_line(self, line: str) -> None:
        if "version" not in self.header and (m := _VERSION_RE.search(line)):
            self.header["version"] = m.group(1)
            return
        if m := _RESOLUTION_RE.search(line):
            grids = self.header.setdefault("grids", [])
            grids.append(
                {
                    "grid": int(m.group(1)),
                    "Lm": int(m.group(2)),
                    "Mm": int(m.group(3)),
                    "N": int(m.group(4)),
                }
            )
            kind = "nodes" if m.group(5) == "Nodes" else "threads"
            self.header[kind] = int(m.group(6))
            self.header.setdefault("tiling", [int(m.group(7)), int(m.group(8))])
            return
        if m := _OUTPUT_FILE_RE.match(line):
            files = self.header.setdefault("output_files", {})
            files.setdefault(m.group(1).lower(), m.group(2))
            return
        if (m := _FIELD_RE.match(line)) and m.group(1) in _HEADER_FIELDS:
            key = _HEADER_FIELDS[m.group(1)]
            if m.group(2):
                self.header.setdefault(key, m.group(2))

    def _cpp_line(self, line: str) -> bool:
        """True while inside the CPP options block."""
        if not line.strip():
            return not self._cpp  # blank lines before the first option are part of it
        m = _CPP_RE.match(line)
        if m is None:
            return False
        if not m.group(1):  # "!OPTION" means switched off
            self._cpp.append(m.group(2).upper())
        return True

    def _send_header(self) -> list[Metric | Event]:
        self._in_cpp = False
        if self._header_sent or not (self.header or self._cpp):
            return []
        self._header_sent = True
        data = dict(self.header)
        if self._cpp:
            data["cpp_options"] = sorted(set(self._cpp))
        return [Event(type="roms.header", data=data)]

    # -- energy table ----------------------------------------------------------

    def _table_line(self, line: str) -> list[Metric | Event]:
        if _TABLE_HEADER_RE.search(line):
            self._in_table = True
            return []
        if not self._in_table:
            return []
        if m := _STEP_RE.match(line):
            self._step = int(m.group(1))
            self._grid = int(m.group(10)) if m.group(10) else None
            self._model_time_s = self._seconds(
                m.group(2), int(m.group(3)), int(m.group(4)), float(m.group(5))
            )
            values = [_number(m.group(i)) for i in range(6, 10)]
            return self._metrics(_TABLE_METRICS, values)
        if m := _CFL_RE.match(line):
            values = [_number(m.group(i)) for i in range(4, 8)]
            return self._metrics(_CFL_METRICS, values)
        return []

    def _seconds(self, date: str, hh: int, mm: int, ss: float) -> float | None:
        if self.time_ref is None:
            return None
        try:
            day = datetime.strptime(date, "%Y-%m-%d")  # noqa: DTZ007 (model time)
        except ValueError:
            return None
        delta = day - self.time_ref
        return delta.total_seconds() + hh * 3600 + mm * 60 + ss

    def _metrics(self, names: tuple[str, ...], values: list[float | None]) -> list[Metric | Event]:
        return [
            Metric(
                name=name,
                value=value,
                step=self._step,
                model_time_s=self._model_time_s,
                grid=self._grid,
            )
            for name, value in zip(names, values, strict=True)
            if value is not None
        ]

    # -- events ----------------------------------------------------------------

    def _event_line(self, line: str) -> list[Metric | Event]:
        out: list[Metric | Event] = []
        stripped = line.strip()
        if stripped.startswith("Blowing-up") and self._blowup is None:
            self._blowup = Event(
                type="blowup",
                step=self._step,
                model_time_s=self._model_time_s,
                grid=self._grid,
                message=stripped,
            )
            return out
        if stripped.startswith("REASON:") and self._blowup is not None and not self._blowup_sent:
            self._blowup.message = stripped[len("REASON:") :].strip()
            return self._send_blowup()
        if m := _FOUND_ERROR_RE.search(line):
            flag = int(m.group(1))
            if flag != 1 and self._fatal is None:  # exit flag 1 is a blow-up
                self._fatal = Event(
                    type="fatal",
                    step=self._step,
                    model_time_s=self._model_time_s,
                    data={"exit_flag": flag, "line": int(m.group(2)), "source": m.group(3)},
                )
            return out
        if self._fatal is not None and not self._fatal_sent and self._fatal.message is None:
            if stripped:
                self._fatal.message = stripped
                return self._send_fatal()
            return out
        if m := _CREATE_RE.match(line):
            out.append(
                Event(
                    type="file_create",
                    grid=int(m.group(2)),
                    step=self._step,
                    message=m.group(3),
                    data={"kind": m.group(1), "path": m.group(3)},
                )
            )
            return out
        if m := _PROFILE_START_RE.search(line):
            out += self._send_profile()
            self._profile_grid = int(m.group(1))
            return out
        if self._profile_grid is not None:
            if m := _PROFILE_LINE_RE.match(line):
                self._profile[m.group(1)] = float(m.group(2))
            elif stripped.startswith("Total:"):
                out += self._send_profile()
            return out
        if stripped.startswith("ROMS: DONE"):
            out.append(Event(type="finished", step=self._step, message=stripped))
        elif m := _WALL_RE.search(line):
            days, hours, minutes, seconds = (int(g) for g in m.groups())
            wall = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
            out.append(Event(type="roms.wall_clock", data={"seconds": wall}))
        return out

    def _send_blowup(self) -> list[Metric | Event]:
        if self._blowup is None or self._blowup_sent:
            return []
        self._blowup_sent = True
        return [self._blowup]

    def _send_fatal(self) -> list[Metric | Event]:
        if self._fatal is None or self._fatal_sent:
            return []
        self._fatal_sent = True
        return [self._fatal]

    def _send_profile(self) -> list[Metric | Event]:
        if self._profile_grid is None:
            return []
        event = Event(type="timing", grid=self._profile_grid, data={"regions_s": self._profile})
        self._profile_grid, self._profile = None, {}
        return [event] if event.data and event.data["regions_s"] else []
