# SPDX-License-Identifier: Apache-2.0
"""What SCHISM reads and writes: fixed file names in the run directory.

SCHISM takes no file names on its command line or in ``param.nml``: every config and
input file has a fixed name in the directory it is launched from, and every output goes
to ``outputs/``. Whether a file is read depends on ``param.nml`` switches and on the
modules compiled in (the executable name lists them).

Adding a SCHISM file or module means adding rows here, not changing the adapter logic.
Verified against ``src/Hydro/schism_init.F90``, ``src/CMakeLists.txt`` and
``sample_inputs/`` in github.com/schism-dev/schism.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sounding.adapters.schism.namelist import Namelist

Condition = Callable[[Namelist], bool]


def _num(nml: Namelist, group: str, name: str, default: float = 0) -> float:
    value = nml.get(group, name, default)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _elem(nml: Namelist, group: str, name: str, index: int, default: float = 0) -> float:
    """Element ``index`` (1-based) of an array set as ``name(i) = ...``."""
    value: Any = nml.get(group, name)
    if isinstance(value, list) and 0 < index <= len(value):
        value = value[index - 1]
    elif isinstance(value, dict):
        value = value.get(str(index), default)
    else:
        return default
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def opt(name: str, test: Callable[[float], bool]) -> Condition:
    return lambda nml: test(_num(nml, "OPT", name))


def schout(name: str, test: Callable[[float], bool]) -> Condition:
    return lambda nml: test(_num(nml, "SCHOUT", name))


def cold_baroclinic(flag: int) -> Condition:
    """T/S initial conditions: cold start, baroclinic, ``flag_ic(1) == flag``."""
    return lambda nml: (
        _num(nml, "OPT", "ihot") == 0
        and _num(nml, "CORE", "ibc") == 0
        and _elem(nml, "OPT", "flag_ic", 1, 1) == flag
    )


def _tvd(nml: Namelist) -> bool:
    return _num(nml, "OPT", "itr_met") >= 3 and (
        _num(nml, "CORE", "ibc") == 0 or _num(nml, "CORE", "ibtp") == 1
    )


@dataclass(frozen=True)
class ConfigSpec:
    name: str  # file name relative to the run directory
    role: str
    parse: bool = False  # a namelist: parsed into config.parsed[role]
    module: str | None = None  # build option that makes SCHISM read it
    when: Condition | None = None  # param.nml switch that makes SCHISM read it


#: Small text files that configure the run (stored as config blobs).
CONFIGS: tuple[ConfigSpec, ...] = (
    ConfigSpec("param.nml", "main", parse=True),
    ConfigSpec("bctides.in", "tides"),
    ConfigSpec("vgrid.in", "vgrid"),
    ConfigSpec("station.in", "stations", when=schout("iout_sta", lambda v: v != 0)),
    ConfigSpec("hydraulics.in", "hydraulics", when=opt("ihydraulics", lambda v: v != 0)),
    ConfigSpec("source_sink.in", "source_sink", when=opt("if_source", lambda v: v == 1)),
    ConfigSpec("sflux/sflux_inputs.txt", "sflux", when=opt("nws", lambda v: v == 2)),
    ConfigSpec("wwminput.nml", "waves", parse=True, module="USE_WWM"),
    ConfigSpec("sediment.nml", "sediment", parse=True, module="USE_SED"),
    ConfigSpec("sed2d.in", "sed2d", module="USE_SED2D"),
    ConfigSpec("icm.nml", "icm", parse=True, module="USE_ICM"),
    ConfigSpec("cosine.nml", "cosine", parse=True, module="USE_COSINE"),
    ConfigSpec("ice.nml", "ice", parse=True, module="USE_ICE"),
    ConfigSpec("mice.nml", "mice", parse=True, module="USE_MICE"),
    ConfigSpec("gotmturb.nml", "gotm", parse=True, module="USE_GOTM"),
    ConfigSpec("fabm.yaml", "fabm", module="USE_FABM"),
    ConfigSpec("ecosim.in", "ecosim", module="USE_ECO"),
    ConfigSpec("harm.in", "harmonic", module="USE_HA"),
)


@dataclass(frozen=True)
class InputSpec:
    name: str
    role: str
    when: Condition | None = None  # None: read whenever it exists
    always: bool = False  # read by every run (missing → recorded as missing)


#: Input files SCHISM reads under known conditions. Any other ``*.gr3``, ``*.ll``,
#: ``*.th``, ``*.th.nc``, ``*.ic``, ``*.prop`` or ``*.nc`` file in the run directory
#: is recorded as an input too: SCHISM reads such files by fixed name when a switch
#: or module needs them, and the run directory holds nothing else of that kind.
INPUTS: tuple[InputSpec, ...] = (
    InputSpec("hgrid.gr3", "hgrid", always=True),
    InputSpec("hgrid.ll", "hgrid_ll"),
    InputSpec("drag.gr3", "drag", when=opt("nchi", lambda v: v == 0)),
    InputSpec("rough.gr3", "rough", when=opt("nchi", lambda v: v == 1)),
    InputSpec("manning.gr3", "manning", when=opt("nchi", lambda v: v == -1)),
    InputSpec("hotstart.nc", "hotstart", when=opt("ihot", lambda v: v > 0)),
    InputSpec("temp.ic", "temp_ic", when=cold_baroclinic(1)),
    InputSpec("salt.ic", "salt_ic", when=cold_baroclinic(1)),
    InputSpec("ts.ic", "ts_ic", when=cold_baroclinic(2)),
    InputSpec("elev.ic", "elev_ic", when=opt("ic_elev", lambda v: v == 1)),
    InputSpec("tvd.prop", "tvd", when=_tvd),
    InputSpec("wind.th", "wind", when=opt("nws", lambda v: v == 1)),
    InputSpec("vsource.th", "vsource", when=opt("if_source", lambda v: v == 1)),
    InputSpec("vsink.th", "vsink", when=opt("if_source", lambda v: v == 1)),
    InputSpec("msource.th", "msource", when=opt("if_source", lambda v: v == 1)),
    InputSpec("source.nc", "source", when=opt("if_source", lambda v: v == -1)),
)

#: Suffixes of other files in the run directory that are recorded as inputs.
INPUT_SUFFIXES = (".gr3", ".ll", ".th", ".ic", ".prop", ".nc")

#: Atmospheric forcing directory (``nws = 2``) and its files.
SFLUX_DIR, SFLUX_PATTERN = "sflux", "sflux_*.nc"

#: Where SCHISM writes everything; its progress log and fatal-error file.
OUTPUT_DIR = "outputs"
MIRROR = "mirror.out"
FATAL = "fatal.error"
#: Files in ``outputs/`` that are logs or diagnostics, not model output.
NOT_OUTPUTS = frozenset({MIRROR, FATAL})
NOT_OUTPUT_PREFIXES = ("nonfatal_",)
#: ``combine_hotstart7``'s output in ``outputs/`` (see ``combine.py``).
COMBINED_HOTSTART_RE = re.compile(r"^hotstart_it=\d+\.nc$")

#: Build options encoded in the executable name (``pschism_WWM_GOTM_TVD-VL``):
#: tag in the name → option name. Modules come first (``add_module``), then
#: ``define_opt`` options with ``USE_``/``INCLUDE_`` removed, then ``TVD-<limiter>``.
EXE_TAGS: dict[str, str] = {
    **{
        m: f"USE_{m}"
        for m in ("WWM", "COSINE", "ICM", "FIB", "ICE", "MICE", "FABM", "ECO", "SED", "SED2D")
    },
    **{
        t: f"USE_{t}"
        for t in (
            *("SPK", "BMI", "ANALYSIS", "BULK_FAIRALL", "PAHM", "HA", "SIMPLE_WIND"),
            *("GOTM", "MARSH", "GEN", "AGE", "DVD"),
        )
    },
    **{
        t: t
        for t in (
            *("NO_PARMETIS", "DEBUG", "TIMER2", "OLDIO", "UFS_ATMOS", "PREC_EVAP"),
            *("UFS_NWM", "ICM_PH", "UFS_CICE", "UFS_WW3", "BLD_STANDALONE", "SH_MEM_COMM"),
            *("BUILD_TOOLS", "BUILD_SHARED_LIBS"),
        )
    },
    "TIMING": "INCLUDE_TIMING",
}
