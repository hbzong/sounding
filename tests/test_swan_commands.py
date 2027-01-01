# SPDX-License-Identifier: Apache-2.0
"""SWAN command file reader: the syntax rules of the SWAN User Manual, appendix B."""

from __future__ import annotations

from datetime import datetime

from sounding.adapters.swan import model
from sounding.adapters.swan.commands import Token, parse, strip_comments, tokenize


def _t(*args: int) -> datetime:
    """A model time: SWAN times carry no time zone."""
    return datetime(*args)  # noqa: DTZ001


def test_comments() -> None:
    assert strip_comments("WIND 10. 0. ! to the coast") == "WIND 10. 0. "
    assert strip_comments("GEN3 $ third generation $ AGROW") == "GEN3  AGROW"  # $..$ inline
    assert strip_comments("GEN3 $ third generation") == "GEN3 "
    assert strip_comments("POINTS 'a!b$c' FILE 'x.loc'") == "POINTS 'a!b$c' FILE 'x.loc'"


def test_tokens() -> None:
    tokens = tokenize("KEY city='Amsterdam' nnn=314 ,, 3 / 19821014.210000 1.d3 ;")
    assert [(t.kind, t.text, t.name) for t in tokens] == [
        ("word", "KEY", None),
        ("string", "Amsterdam", "CITY"),  # data given by name
        ("number", "314", "NNN"),
        ("empty", "", None),  # two commas: an empty field
        ("number", "3", None),
        ("end", "/", None),
        ("number", "19821014.210000", None),
        ("number", "1.d3", None),
        ("end", ";", None),
    ]
    assert tokens[7].number == 1000.0
    one_zero = [Token("word", "TEST"), Token("number", "1"), Token("number", "0")]
    assert tokenize("TEST 1,0") == one_zero
    unterminated = [Token("word", "POINTS"), Token("string", "unterminated")]
    assert tokenize("POINTS 'unterminated") == unterminated


def test_commands_continuation_titles_and_stop() -> None:
    cf = parse(
        "PROJ 'bay' 'S01'\n"
        "  'first title'\n"  # title lines belong to PROJECT
        "  'second title'\n"
        "BOUNDSPEC SIDE W CCW CONSTANT &\n"
        "   PAR 2.0 8.0 0. 20.\n"
        "compute\n"
        "STOP\n"
        "anything after STOP is ignored\n"
    )
    assert [c.keyword for c in cf.commands] == ["PROJ", "BOUNDSPEC", "COMPUTE", "STOP"]
    assert cf.stopped
    assert cf.commands[1].render() == "BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 8.0 0. 20."
    assert cf.commands[1].line == 4
    assert model.project(cf) == {
        "name": "bay",
        "nr": "S01",
        "title1": "first title",
        "title2": "second title",
    }


def test_keywords_match_by_prefix() -> None:
    cf = parse("COMP\nCOMPUTATION\nBOUNDNEST1 NEST 'n.bnd'\n")
    assert [c.is_("COMP") for c in cf.commands] == [True, True, False]
    assert cf.commands[2].is_("BOU") and cf.commands[2].has("NEST")


def test_computes() -> None:
    cf = parse(
        "MODE NONSTATIONARY\n"
        "COMPUTE STAT 20240101.000000\n"
        "COMPUTE NONSTAT 20240101.000000 10 MIN 20240102.000000\n"
        "COMP NONST 30 SEC 20240102.060000\n"  # begin time: the end of the previous one
        "COMP NONST tbegc=20240103.000000 deltc=1 HR tendc=20240103.12\n"
    )
    comps = model.computes(cf)
    assert comps[0] == model.Compute(stationary=True, start=_t(2024, 1, 1), end=_t(2024, 1, 1))
    assert comps[1] == model.Compute(
        stationary=False, start=_t(2024, 1, 1), end=_t(2024, 1, 2), dt_s=600.0
    )
    assert comps[2] == model.Compute(stationary=False, start=None, end=_t(2024, 1, 2, 6), dt_s=30.0)
    assert comps[3] == model.Compute(
        stationary=False,
        start=_t(2024, 1, 3),
        end=_t(2024, 1, 3, 12),
        dt_s=3600.0,
    )
    assert not model.is_stationary_mode(cf)
    assert model.is_stationary_mode(parse("COMPUTE\n"))


def test_grids() -> None:
    regular = model.grid(parse("CGRID 0. 0. 0. 20000. 10000. 80 40 CIRCLE 36 0.05 1.0 30\n"))
    assert regular is not None and regular.kind == "regular"
    assert regular.dims == {"mxc": 80, "myc": 40, "mdc": 36, "msc": 30}
    assert regular.origin == (0.0, 0.0) and regular.size == (20000.0, 10000.0)
    sector = model.grid(parse("CGRID REG 0 0 0 100 100 10 10 SECTOR 80. 130. 100 0.05 0.25 40\n"))
    assert sector is not None and sector.dims == {"mxc": 10, "myc": 10, "mdc": 100, "msc": 40}
    no_msc = model.grid(parse("CGRID 0 0 0 100 100 10 10 CIRCLE 36 0.05 1.0\n"))
    assert no_msc is not None and "msc" not in no_msc.dims  # SWAN derives it
    curv = model.grid(parse("CGRID CURVILINEAR 50 60 EXC 0. 0. CIRCLE 36 0.05 1.0 30\n"))
    assert curv is not None and curv.kind == "curvilinear" and curv.dims["mxc"] == 50
    mesh = model.grid(
        parse("CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 30\nREADGRID UNSTRUCTURED TRIANGLE 'm'\n")
    )
    assert mesh is not None
    assert (mesh.unstructured_format, mesh.unstructured_base) == ("triangle", "m")
    adcirc = model.grid(parse("CGRID UNSTRUC CIRCLE 36 0.05 1.0 30\nREADGRID UNSTRUC\n"))
    assert adcirc is not None and adcirc.unstructured_format == "adcirc"  # fort.14


def test_file_uses() -> None:
    cf = parse(
        "READGRID UNSTRUCTURED TRIANGLE 'mesh'\n"
        "READINP BOTTOM 1. 'dir\\bay.bot' 1 0 FREE\n"  # SWAN swaps \\ for /
        "READINP WIND 1. SERIES 'winds.txt' 1 0 FREE\n"
        "BOUND SHAPE JONSWAP 3.3 PEAK DSPR POWER\n"
        "BOUNDSPEC SIDE W CCW VARIABLE FILE 0. 'a.bnd' 1 500. 'b.bnd' 1\n"
        "BOUNDNEST1 NEST '../coarse/nest.bnd' CLOSED\n"
        "INITIAL HOTSTART 'prev.hot'\n"
        "POINTS 'buoys' FILE 'bay.loc'\n"
        "TABLE 'buoys' HEAD 'bay.tab' HS\n"
        "TABLE 'buoys' HS\n"  # to PRINT
        "SPECOUT 'buoys' SPEC2D ABS 'bay.spc'\n"
        "BLOCK 'COMPGRID' NOHEAD 'bay.mat' LAYOUT 3 HS\n"
        "NGRID 'nest' 8000. 2000. 0. 6000. 6000. 24 24\n"
        "NESTOUT 'nest' 'nest.bnd'\n"
        "COMPUTE\n"
        "HOTFILE 'next.hot'\n"
    )
    uses = [(u.role, u.name, u.direction) for u in model.file_uses(cf)]
    assert uses == [
        ("grid", "mesh.node", "in"),
        ("grid", "mesh.ele", "in"),
        ("bottom", "dir/bay.bot", "in"),
        ("wind", "winds.txt", "in"),
        ("boundary", "a.bnd", "in"),
        ("boundary", "b.bnd", "in"),
        ("nest", "../coarse/nest.bnd", "in"),
        ("hotstart", "prev.hot", "in"),
        ("locations", "bay.loc", "in"),
        ("table", "bay.tab", "out"),
        ("spectra", "bay.spc", "out"),
        ("block", "bay.mat", "out"),
        ("nest", "nest.bnd", "out"),
        ("hotstart", "next.hot", "out"),
    ]
    parallel = {u.name: u.fileset_suffix for u in model.file_uses(cf, ntasks=4)}
    assert parallel["prev.hot"] == parallel["next.hot"] == "-[0-9][0-9][0-9]"
    assert parallel["bay.tab"] is None  # collected by the master rank
    single = parse("INITIAL HOTSTART SINGLE 'joined.hot'\n")
    assert model.file_uses(single, ntasks=4)[0].fileset_suffix is None


def test_times() -> None:
    assert model.parse_time(Token("number", "19870530.153000")) == _t(1987, 5, 30, 15, 30)
    assert model.parse_time(Token("number", "20240103.12")) == _t(2024, 1, 3, 12)
    assert model.parse_time(Token("word", "30-May-87")) is None
    assert model.parse_time(Token("number", "20241340.000000")) is None
