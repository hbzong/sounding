# SPDX-License-Identifier: Apache-2.0
"""Fortran namelist parser, on SCHISM's own sample namelists."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sounding.adapters.schism.namelist import parse

UPSTREAM = Path(__file__).parent / "fixtures" / "schism" / "upstream"


@pytest.mark.parametrize(
    ("name", "groups"),
    [
        ("param.nml", {"CORE", "OPT", "SCHOUT"}),
        ("sediment.nml", {"SED_CORE", "SED_OPT"}),
        ("wwminput.nml", {"PROC", "GRID", "HISTORY", "STATION", "HOTFILE"}),
        ("icm.nml", {"MARCO", "CORE", "SFM"}),
    ],
)
def test_upstream_namelists_parse_cleanly(name: str, groups: set[str]) -> None:
    nml = parse((UPSTREAM / name).read_text(errors="replace"))
    assert nml.problems == []
    assert groups <= set(nml.groups)
    json.dumps(nml.to_dict())  # stored as config.parsed


def test_param_nml_values() -> None:
    nml = parse((UPSTREAM / "param.nml").read_text())
    assert nml.get("CORE", "dt") == 100.0
    assert nml.get("core", "IPRE") == 0  # case-insensitive lookup
    assert nml.get("OPT", "start_year") == 2000
    assert nml.get("OPT", "shw") == 4184.0  # "4184.d0"
    flag_ic = nml.get("OPT", "flag_ic")  # flag_ic(4) is commented out upstream
    assert flag_ic["1"] == 1 and "4" not in flag_ic
    inu_tr = nml.get("OPT", "inu_tr")
    assert isinstance(inu_tr, list) and inu_tr[:2] == [0, 0]
    iof = nml.get("SCHOUT", "iof_hydro")
    assert isinstance(iof, list) and iof[0] == 1  # iof_hydro(1) = 1: elevation
    assert list(flag_ic)[:4] == ["1", "2", "3", "5"]  # numeric order, not string order


def test_wwm_strings_and_logicals() -> None:
    proc = parse((UPSTREAM / "wwminput.nml").read_text()).groups["PROC"]
    assert proc["procname"] == "Isabel"
    assert proc["lsphe"] is True and proc["lstea"] is False
    assert proc["begtc"] == "20030908.000000"


def test_syntax_details() -> None:
    text = """
    junk before the group is ignored
    &CORE
      a = 1, b = 2.5d-3  c=.true. ! comment, with = and / inside
      s = 'it''s / here', t = "x!y"
      arr = 3*0, 7
      v(2) = 5
      v(1) = 4
      w(3) = 1
      n = 1,,3
      skip = 2*
    /
    $OLD
      x = F
    $END
    """
    nml = parse(text)
    assert nml.problems == []
    core = nml.groups["CORE"]
    assert core["a"] == 1 and core["b"] == 2.5e-3 and core["c"] is True
    assert core["s"] == "it's / here" and core["t"] == "x!y"
    assert core["arr"] == [0, 0, 0, 7]
    assert core["v"] == [4, 5]
    assert core["w"] == {"3": 1}
    assert core["n"] == [1, 3]
    assert "skip" not in core
    assert nml.groups["OLD"] == {"x": False}


def test_problems_are_reported_not_raised() -> None:
    nml = parse("&A\n x = 1\n = 9\n z = 3\n&B\n y = 2\n/\n")
    assert nml.groups["A"] == {"x": 1, "z": 3} and nml.groups["B"] == {"y": 2}
    assert len(nml.problems) == 3  # stray '=', stray '9', A not terminated
