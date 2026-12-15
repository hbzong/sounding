# SPDX-License-Identifier: Apache-2.0
"""What ROMS keywords mean: sub-scripts, input files and output files.

Adding a ROMS component means adding rows here, not changing the adapter logic.
Verified against ``ROMS/Utility/read_phypar.F``, ``read_fltpar.F``, ``read_asspar.F``
and ``ROMS/External/*.in`` in github.com/myroms/roms.
"""

from __future__ import annotations

from dataclasses import dataclass

from sounding.core.models import Direction

#: CPP options that activate one of the biology models (any of them reads BPARNAM).
BIOLOGY_OPTIONS = frozenset(
    {
        "BIO_FENNEL",
        "ECOSIM",
        "HYPOXIA_SRM",
        "NEMURO",
        "NPZD_FRANKS",
        "NPZD_IRON",
        "NPZD_POWELL",
        "RED_TIDE",
        "BIO_UMAINE",
        "BIO_ECB",
    }
)

#: CPP options of drivers that read APARNAM (4D-Var, adjoint-based analyses).
ASSIMILATION_OPTIONS = frozenset(
    {
        "I4DVAR",
        "RBL4DVAR",
        "R4DVAR",
        "SP4DVAR",
        "SPLIT_I4DVAR",
        "SPLIT_RBL4DVAR",
        "SPLIT_R4DVAR",
        "SPLIT_SP4DVAR",
        "TL_R4DVAR",
        "W4DPSAS",
        "W4DVAR",
        "ARRAY_MODES",
        "CLIPPING",
        "CORRELATION",
        "ENSEMBLE",
        "FT_EIGENMODES",
        "FORCING_SV",
        "HESSIAN_FSV",
        "HESSIAN_SO",
        "HESSIAN_SV",
        "OPT_PERTURBATION",
        "OPT_OBSERVATIONS",
        "PICARD_TEST",
        "SANITY_CHECK",
        "STOCHASTIC_OPT",
        "TLM_CHECK",
    }
)


@dataclass(frozen=True)
class SubScript:
    """A keyword whose value names another input script."""

    role: str
    #: Read by ROMS when any of these CPP options is on; None: always read.
    cpp: frozenset[str] | None
    #: Parse it with the KEYWORD = value parser (False for YAML, user files, ...).
    parse: bool = True


SUBSCRIPTS: dict[str, SubScript] = {
    "VARNAME": SubScript("varinfo", None, parse=False),
    "SPOSNAM": SubScript("stations", frozenset({"STATIONS"})),
    "FPOSNAM": SubScript("floats", frozenset({"FLOATS"})),
    "FBIONAM": SubScript("floats_behavior", frozenset({"FLOAT_BIOLOGY"})),
    "BPARNAM": SubScript("biology", BIOLOGY_OPTIONS),
    "SPARNAM": SubScript("sediment", frozenset({"SEDIMENT"})),
    "IPARNAM": SubScript("ice", frozenset({"ICE_MODEL"})),
    "VEGNAME": SubScript("vegetation", frozenset({"VEGETATION"})),
    "VEGNAM": SubScript("vegetation", frozenset({"VEGETATION"})),
    "APARNAM": SubScript("assimilation", ASSIMILATION_OPTIONS),
    "USRNAME": SubScript("user", frozenset(), parse=False),  # application-defined
}

#: Top-level keywords of a coupling script (``coupling_*.in``): child -> (role, adapter).
COUPLING_CHILDREN: dict[str, tuple[str, str | None]] = {
    "INPname(ocean)": ("main", None),  # parsed by this adapter
    "INPname(waves)": ("waves", "swan"),
    "INPname(atmos)": ("atmos", "wrf"),
    "CPLname": ("coupling_data", None),
}


@dataclass(frozen=True)
class FileKeyword:
    role: str
    direction: Direction
    #: Keyword holding the number of files per grid (e.g. NFFILES); None: one per grid.
    per_grid: str | None = None
    #: Recorded only if the file exists, or if one of these logical switches is on.
    #: None: always recorded (ROMS always reads it).
    switches: tuple[str, ...] | None = ()


#: Input files named in the main script.
MAIN_INPUTS: dict[str, FileKeyword] = {
    "GRDNAME": FileKeyword("grid", "in", switches=None),
    "ININAME": FileKeyword("ini", "in", switches=None),
    "BRYNAME": FileKeyword("bry", "in", per_grid="NBCFILES"),
    "CLMNAME": FileKeyword(
        "clm",
        "in",
        per_grid="NCLMFILES",
        switches=(
            "LsshCLM",
            "Lm2CLM",
            "Lm3CLM",
            "LtracerCLM",
            "LnudgeM2CLM",
            "LnudgeM3CLM",
            "LnudgeTCLM",
        ),
    ),
    "NUDNAME": FileKeyword("nudg", "in", switches=("LnudgeM2CLM", "LnudgeM3CLM", "LnudgeTCLM")),
    "SSFNAME": FileKeyword("rivers", "in", switches=("LuvSrc", "LwSrc", "LtracerSrc")),
    "TIDENAME": FileKeyword("tide", "in"),
    "FRCNAME": FileKeyword("frc", "in", per_grid="NFFILES"),
    "NGCNAME": FileKeyword("ngc", "in", switches=None),  # read whenever Ngrids > 1
}

#: Files named in the assimilation script (``s4dvar.in``).
ASSIMILATION_FILES: dict[str, FileKeyword] = {
    "SVCname": FileKeyword("svc", "in"),
    "INCname": FileKeyword("inc", "in"),
    "STDnameM": FileKeyword("std_m", "in"),
    "STDnameI": FileKeyword("std_i", "in"),
    "STDnameB": FileKeyword("std_b", "in"),
    "STDnameF": FileKeyword("std_f", "in"),
    "STDnameC": FileKeyword("std_c", "in"),
    "OBSname": FileKeyword("obs", "inout", switches=None),
    "HSSname": FileKeyword("hss", "inout"),
    "LCZname": FileKeyword("lcz", "inout"),
    "MODname": FileKeyword("mod", "out"),
    "ERRname": FileKeyword("err", "out"),
    "LZEname": FileKeyword("lze", "out"),
}


@dataclass(frozen=True)
class OutputKeyword:
    role: str
    #: Keyword with the number of time records per new file (NDEFHIS ...); when it is
    #: positive ROMS writes ``<name>_0001.nc``, ``<name>_0002.nc``, ...
    split: str | None = None


MAIN_OUTPUTS: dict[str, OutputKeyword] = {
    "HISNAME": OutputKeyword("his", "NDEFHIS"),
    "AVGNAME": OutputKeyword("avg", "NDEFAVG"),
    "DIANAME": OutputKeyword("dia", "NDEFDIA"),
    "QCKNAME": OutputKeyword("qck", "NDEFQCK"),
    "RSTNAME": OutputKeyword("rst"),
    "STANAME": OutputKeyword("sta"),
    "FLTNAME": OutputKeyword("flt"),
    "XTRNAME": OutputKeyword("xtr", "NDEFXTR"),
    "TLMNAME": OutputKeyword("tlm", "NDEFTLM"),
    "ADJNAME": OutputKeyword("adj", "NDEFADJ"),
    "HARNAME": OutputKeyword("har"),
    "GSTNAME": OutputKeyword("gst"),
}
