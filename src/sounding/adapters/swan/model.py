# SPDX-License-Identifier: Apache-2.0
"""What a SWAN command file means, for the few commands sounding needs.

Keyword prefixes are the ones SWAN itself checks (``swanpre1.ftn``, ``swanpre2.ftn``):
``READ`` reads an input grid (``READINP``) or the grid itself (``READGRID``), told apart
by the next keyword; every ``BOUNDSPEC`` / ``BOUNDNEST1-3`` / ``BOUND SHAPE`` command is
``BOU`` followed by the keyword that selects it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import Literal

from sounding.adapters.swan.commands import Command, CommandFile, Token

Direction = Literal["in", "out"]

#: ``READINP`` quantities (the keyword SWAN checks) -> input role.
READINP_ROLES: tuple[tuple[str, str], ...] = (
    ("BOT", "bottom"),
    ("CUR", "current"),
    ("VX", "current"),
    ("VY", "current"),
    ("FR", "friction"),
    ("WI", "wind"),
    ("WX", "wind"),
    ("WY", "wind"),
    ("WLEV", "wlevel"),
    ("ASTD", "air_sea_temperature"),
    ("NPLA", "vegetation"),
    ("TURB", "turbulence"),
    ("MUDL", "mud"),
    ("AICE", "ice"),
    ("HICE", "ice"),
    ("HSS", "surfbeat"),
    ("IGHS", "surfbeat"),
    ("TSS", "surfbeat"),
    ("IGTM", "surfbeat"),
    ("DSS", "surfbeat"),
    ("IGDIR", "surfbeat"),
)

#: ``COMPUTE NONSTAT`` / ``NESTOUT`` / ``READINP ... NONSTAT`` time units.
UNITS_S = {"SEC": 1.0, "MIN": 60.0, "HR": 3600.0, "DAY": 86400.0}


@dataclass(frozen=True)
class FileUse:
    role: str
    name: str
    """As written in the command file (relative to the run directory, ``/`` separated)."""
    direction: Direction
    command: str
    line: int
    fileset_suffix: str | None = None
    """For files written or read once per MPI rank: the suffix pattern (``-[0-9][0-9][0-9]``)."""
    series: bool = False
    """``READINP ... SERIES 'fname'``: the file lists the input files, one per line."""


@dataclass
class Compute:
    stationary: bool
    start: datetime | None = None
    end: datetime | None = None
    dt_s: float | None = None


@dataclass
class Grid:
    kind: Literal["regular", "curvilinear", "unstructured"]
    dims: dict[str, int] = field(default_factory=dict)
    origin: tuple[float, float] | None = None
    size: tuple[float, float] | None = None
    angle: float | None = None
    unstructured_format: str | None = None  # adcirc, triangle, easymesh
    unstructured_base: str | None = None


def _norm(name: str) -> str:
    # SWAN swaps the directory separator of the command file for the system's
    return name.strip().replace("\\", "/")


def parse_time(token: Token | None) -> datetime | None:
    """SWAN's default (ISO) time notation ``19870530.153000``."""
    if token is None:
        return None
    text = token.text
    day, _, clock = text.partition(".")
    if len(day) != 8 or not day.isdigit() or (clock and not clock.isdigit()):
        return None
    clock = (clock + "000000")[:6]
    try:
        return datetime.strptime(day + clock, "%Y%m%d%H%M%S")  # noqa: DTZ007 (model time)
    except ValueError:
        return None


def _numbers(tokens: list[Token]) -> list[float]:
    return [t.number for t in tokens if t.number is not None and t.name is None]


def _named(tokens: list[Token]) -> dict[str, Token]:
    return {t.name: t for t in tokens if t.name}


def is_stationary_mode(cf: CommandFile) -> bool:
    mode = cf.first("MODE")
    return mode is None or not mode.has("NONST")


def spherical(cf: CommandFile) -> bool:
    coord = cf.first("COORD")
    return coord is not None and coord.has("SPHE")


def computes(cf: CommandFile) -> list[Compute]:
    found: list[Compute] = []
    for c in cf.find("COMP"):
        if c.has("NONST"):
            tokens = c.after("NONST")
            named = _named(tokens)
            unit_at = next(
                (i for i, t in enumerate(tokens) if t.kind == "word" and t.upper[:3] in UNITS_S),
                None,
            )
            if unit_at is None and not named:
                found.append(Compute(stationary=False))
                continue
            before = tokens[:unit_at] if unit_at is not None else []
            after = tokens[unit_at + 1 :] if unit_at is not None else []
            unit = UNITS_S[tokens[unit_at].upper[:3]] if unit_at is not None else 1.0
            data = [t for t in before if t.kind == "number" and t.name is None]
            dt = data[-1].number if data else None
            start = parse_time(named.get("TBEGC") or (data[-2] if len(data) >= 2 else None))
            end_tok = named.get("TENDC") or next((t for t in after if t.kind == "number"), None)
            if "DELTC" in named:
                dt = named["DELTC"].number
            found.append(
                Compute(
                    stationary=False,
                    start=start,
                    end=parse_time(end_tok),
                    dt_s=dt * unit if dt is not None and dt > 0 else None,
                )
            )
        else:
            data = [t for t in c.after("STAT") if t.kind == "number"] if c.has("STAT") else []
            when = parse_time(_named(c.tokens).get("TIME") or (data[0] if data else None))
            found.append(Compute(stationary=True, start=when, end=when))
    return found


def grid(cf: CommandFile) -> Grid | None:
    c = cf.first("CGRID")
    if c is None:
        return None
    named = _named(c.tokens)
    if c.has("UNSTRUC"):
        g = Grid(kind="unstructured")
        spectral = c.tokens
    elif c.has("CURV"):
        g = Grid(kind="curvilinear")
        nums = _numbers(c.after("CURV"))
        if len(nums) >= 2:
            g.dims.update(mxc=int(nums[0]), myc=int(nums[1]))
        spectral = c.tokens
    else:
        g = Grid(kind="regular")
        head: list[Token] = []
        for t in c.tokens:
            if t.kind == "word" and t.upper.startswith(("CIR", "SEC")):
                break
            head.append(t)
        nums = _numbers(head)
        if len(nums) >= 7:
            g.origin, g.angle, g.size = (nums[0], nums[1]), nums[2], (nums[3], nums[4])
            g.dims.update(mxc=int(nums[5]), myc=int(nums[6]))
        spectral = c.tokens
    for key in ("MXC", "MYC"):
        if key in named and named[key].number is not None:
            g.dims[key.lower()] = int(named[key].number or 0)
    circle = next(
        (i for i, t in enumerate(spectral) if t.kind == "word" and t.upper.startswith("CIR")), None
    )
    sector = next(
        (i for i, t in enumerate(spectral) if t.kind == "word" and t.upper.startswith("SEC")), None
    )
    if circle is not None:
        nums = _numbers(spectral[circle + 1 :])
    elif sector is not None:
        nums = _numbers(spectral[sector + 1 :])[2:]  # [dir1] [dir2] first
    else:
        nums = []
    if nums:
        g.dims["mdc"] = int(nums[0])
    if len(nums) >= 4:  # [mdc] [flow] [fhigh] [msc]
        g.dims["msc"] = int(nums[3])
    for key in ("MDC", "MSC"):
        if key in named and named[key].number is not None:
            g.dims[key.lower()] = int(named[key].number or 0)
    reader = next((r for r in cf.find("READ") if r.has("UNSTRUC")), None)
    if g.kind == "unstructured" and reader is not None:
        strings = reader.strings()
        if reader.has("TRIA"):
            g.unstructured_format, g.unstructured_base = (
                "triangle",
                (strings[0] if strings else None),
            )
        elif reader.has("EASY"):
            g.unstructured_format, g.unstructured_base = (
                "easymesh",
                (strings[0] if strings else None),
            )
        else:
            g.unstructured_format = "adcirc"
    return g


def _uses_in(c: Command, ntasks: int | None) -> list[FileUse]:
    def use(role: str, name: str, suffix: str | None = None) -> FileUse:
        return FileUse(role, _norm(name), "in", c.keyword, c.line, suffix)

    strings = c.strings()
    if c.is_("READ"):
        if c.has("UNSTRUC"):
            if c.has("TRIA") and strings:
                return [use("grid", strings[0] + ".node"), use("grid", strings[0] + ".ele")]
            if c.has("EASY") and strings:
                return [use("grid", strings[0] + ".n"), use("grid", strings[0] + ".e")]
            return [use("grid", "fort.14")]
        if c.has("COOR"):
            return [use("grid_coordinates", s) for s in strings]
        first = next((t for t in c.tokens if t.kind == "word"), None)
        role = "input"
        if first is not None:
            role = next((r for k, r in READINP_ROLES if first.upper.startswith(k)), "input")
        series = c.has("SERIES")
        return [dataclasses.replace(use(role, s), series=series) for s in strings]
    if c.is_("BOU"):
        if c.has("SHAP"):
            return []
        if c.has("NEST"):
            return [use("nest", s) for s in strings]
        return [use("boundary", s) for s in strings]
    if c.is_("INIT") and c.has("HOTS") and strings:
        single = c.has("SING") or not ntasks or ntasks <= 1
        return [use("hotstart", strings[0], None if single else "-[0-9][0-9][0-9]")]
    if c.is_("POI") and c.has("FILE"):
        return [use("locations", s) for s in strings[1:]]
    return []


def _uses_out(c: Command, ntasks: int | None) -> list[FileUse]:
    def use(role: str, name: str, suffix: str | None = None) -> FileUse:
        return FileUse(role, _norm(name), "out", c.keyword, c.line, suffix)

    strings = c.strings()
    if c.is_("TAB") and len(strings) >= 2:  # 'sname' alone: the table goes to PRINT
        return [use("table", strings[1])]
    if c.is_("BLO") and len(strings) >= 2:
        return [use("block", strings[1])]
    if c.is_("SPEC") and len(strings) >= 2:
        return [use("spectra", strings[1])]
    if c.is_("NEST") and len(strings) >= 2:
        return [use("nest", strings[1])]
    if (c.is_("HOTF") or c.is_("REST") or c.is_("BACK")) and strings:
        return [use("hotstart", strings[0], "-[0-9][0-9][0-9]" if ntasks and ntasks > 1 else None)]
    return []


def file_uses(cf: CommandFile, ntasks: int | None = None) -> list[FileUse]:
    """Every file the command file names, in order."""
    uses: list[FileUse] = []
    for c in cf.commands:
        uses.extend(_uses_in(c, ntasks))
        uses.extend(_uses_out(c, ntasks))
    return uses


def project(cf: CommandFile) -> dict[str, str]:
    c = cf.first("PROJ")
    if c is None:
        return {}
    strings = c.strings()
    info = {"name": strings[0]} if strings else {}
    if len(strings) >= 2:
        info["nr"] = strings[1]
    for i, title in enumerate(strings[2:5], start=1):
        info[f"title{i}"] = title
    return info


def summary(cf: CommandFile) -> dict[str, object]:
    """``config.parsed["main"]``: the commands as written plus what they mean."""
    out: dict[str, object] = {"commands": [c.render() for c in cf.commands]}
    proj = project(cf)
    if proj:
        out["project"] = proj
    out["mode"] = "stationary" if is_stationary_mode(cf) else "nonstationary"
    if cf.first("MODE") is not None and cf.first("MODE").has("ONED"):  # type: ignore[union-attr]
        out["dimension"] = 1
    out["coordinates"] = "spherical" if spherical(cf) else "cartesian"
    g = grid(cf)
    if g is not None:
        gd: dict[str, object] = {"kind": g.kind, **g.dims}
        if g.unstructured_format:
            gd["format"] = g.unstructured_format
        out["grid"] = gd
    comps = []
    for comp in computes(cf):
        cd: dict[str, object] = {"stationary": comp.stationary}
        if comp.start:
            cd["start"] = comp.start.isoformat()
        if comp.end and not comp.stationary:
            cd["end"] = comp.end.isoformat()
        if comp.dt_s:
            cd["dt_s"] = comp.dt_s
        comps.append(cd)
    if comps:
        out["compute"] = comps
    if not cf.stopped:
        out["stop_missing"] = True
    return out


def hotstart_name(cf: CommandFile) -> str | None:
    init = next((c for c in cf.find("INIT") if c.has("HOTS")), None)
    if init is None:
        return None
    strings = init.strings()
    return _norm(strings[0]) if strings else None


def nest_name(cf: CommandFile) -> str | None:
    bou = next((c for c in cf.find("BOU") if c.has("NEST") and not c.has("SHAP")), None)
    if bou is None:
        return None
    strings = bou.strings()
    return _norm(strings[0]) if strings else None


def posix(name: str) -> PurePosixPath:
    return PurePosixPath(_norm(name))


def seconds(delta: timedelta) -> float:
    return delta.total_seconds()
