# SPDX-License-Identifier: Apache-2.0
"""ROMS adapter: input-script parser and config tree, against real upstream scripts."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path, PurePosixPath

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import Event, ParsedConfig, RunContext, RunOutcome
from sounding.adapters.roms import RomsAdapter
from sounding.adapters.roms.config import convert, parse
from sounding.adapters.testing import assert_adapter_contract
from sounding.core import lifecycle
from sounding.core.registry import load_adapters, select_adapter
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "tests" / "fixtures" / "roms" / "upstream"
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
ROMS = RomsAdapter()


def _place(base: Path, files: dict[str, str]) -> None:
    """Copy upstream fixtures (value) to paths under ``base`` (key)."""
    for dest, name in files.items():
        target = base / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(UPSTREAM / name, target)


def _touch(base: Path, *names: str) -> None:
    for name in names:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"CDF\x01" + name.encode())


def _wc13(tmp_path: Path) -> Path:
    """The WC13 4D-Var case laid out as roms_wc13.in expects (data three levels up)."""
    cwd = tmp_path / "work" / "WC13" / "I4DVAR"
    _place(
        cwd,
        {
            "roms_wc13.in": "roms_wc13.in",
            "i4dvar.in": "s4dvar.in",
            "ROMS/External/varinfo.yaml": "varinfo.yaml",
        },
    )
    data = "../../../roms_test/WC13/Data"
    forcing = ["lwrad_down", "Pair", "Qair", "rain", "swrad", "Tair", "wind"]
    _touch(
        cwd,
        f"{data}/wc13_grd.nc",
        f"{data}/wc13_ecco_bry.nc",
        *(f"{data}/coamps_wc13_{f}.nc" for f in forcing),
        "wc13_ini.nc",
        "roms_obs.nc",
    )
    return cwd


def _cfg(ctx: RunContext) -> ParsedConfig:
    files = ROMS.discover_config(ctx)
    for f in files:  # what the core's config snapshot would set
        if f.path is not None and f.source == "file":
            f.exists = Path(f.path).is_file()
    return ROMS.parse_config(ctx, files)


# ------------------------------------------------------------------- the parser


@pytest.mark.parametrize("name", sorted(p.name for p in UPSTREAM.glob("*.in")))
def test_every_upstream_script_parses_cleanly(name: str) -> None:
    script = parse((UPSTREAM / name).read_text(encoding="utf-8"))
    assert script.problems == []
    assert script.entries
    json.dumps(script.to_dict())


def test_wc13_values() -> None:
    script = parse((UPSTREAM / "roms_wc13.in").read_text(encoding="utf-8"))
    d = script.to_dict()
    assert d["TITLE"] == "California Current System, 1/3 degree resolution"
    assert (d["Lm"], d["Mm"], d["N"], d["DT"], d["NTIMES"]) == (54, 53, 30, 1800.0, 192)
    assert d["AKT_BAK"] == [1e-5, 1e-5] and d["LtracerSponge"] == [True, True]
    assert d["LBC(isTvar)"] == ["Cla", "Cla", "Clo", "Cla"] * 2  # "\" continuation
    entry = script.get("FRCNAME")
    assert entry is not None and entry.plural and len(entry.entries) == 7
    assert entry.entries[0] == ["../../../roms_test/WC13/Data/coamps_wc13_lwrad_down.nc"]
    assert script.get("VARNAME") is not None and not script.get("VARNAME").plural  # type: ignore[union-attr]


def test_tables() -> None:
    floats = parse((UPSTREAM / "floats_upwelling.in").read_text(encoding="utf-8")).to_dict()
    pos = floats["POS"]
    assert pos["value"].startswith("G, C, T, N")
    assert pos["rows"][0] == [1, 0, 1, 1, 0.1, 10.0, 5.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    behavior = parse((UPSTREAM / "behavior_oyster.in").read_text(encoding="utf-8")).to_dict()
    table = behavior["swim_table"]["rows"]
    assert len(table) == 24 and {len(row) for row in table} == {58}  # swim_table(58,24)


def test_syntax_details() -> None:
    script = parse(
        "! comment\n"
        "AKT_BAK == 2*1.0d-6  2*5.0D-6   ! m2/s\n"
        "FRCNAME == a1.nc |\n"
        "           a2.nc \\\n"
        "\n"
        "           b1.nc\n"
        "  Lfoo = .true.\n"
        "junk without equals\n"
        "TAIL == x \\\n"
    )
    assert script.values("AKT_BAK") == [1e-6, 1e-6, 5e-6, 5e-6]
    assert script.get("FRCNAME").entries == [["a1.nc", "a2.nc"], ["b1.nc"]]  # type: ignore[union-attr]
    assert script.first("Lfoo") is True
    assert len(script.problems) == 2  # the junk line and the dangling continuation
    assert script.values("TAIL") == ["x"]


@pytest.mark.parametrize(
    ("token", "value"),
    [
        ("54", 54),
        ("-2.0d0", -2.0),
        ("1.0D-15", 1e-15),
        (".5", 0.5),
        ("T", True),
        ("f", False),
        ("U3", "U3"),
        ("roms_his.nc", "roms_his.nc"),
        ("1.e3", 1000.0),
    ],
)
def test_convert(token: str, value: object) -> None:
    assert convert(token) == value and type(convert(token)) is type(value)


# ------------------------------------------------------------------ detection


def test_detect(tmp_path: Path) -> None:
    _place(tmp_path, {"ocean.in": "roms_upwelling.in", "notes.in": "License_ROMS.md"})
    score = lambda *cmd: ROMS.detect(RunContext(cmd=cmd, cwd=tmp_path))  # noqa: E731
    assert score("srun", "-n", "4", "./romsM", "ocean.in") == 0.95
    assert score("oceanS") == 0.9
    assert score("./my_model", "ocean.in") == 0.6  # recognised by the script alone
    assert score("./my_model", "notes.in") == 0.0
    assert score("python", "x.py") == 0.0
    assert (
        ROMS.detect(RunContext(cmd=("romsG",), cwd=tmp_path, stdin=tmp_path / "ocean.in")) == 0.95
    )


def test_registry_prefers_roms(tmp_path: Path) -> None:
    _place(tmp_path, {"ocean.in": "roms_upwelling.in"})
    adapters = load_adapters()
    chosen = select_adapter(RunContext(cmd=("romsM", "ocean.in"), cwd=tmp_path), adapters, None)
    assert chosen.name == "roms"


# ---------------------------------------------------------------- WC13 4D-Var


def test_wc13_contract(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    assert_adapter_contract(
        ROMS, RunContext(cmd=("mpirun", "-np", "4", "romsM", "roms_wc13.in"), cwd=cwd)
    )


def test_wc13_config_tree(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    cfg = _cfg(RunContext(cmd=("mpirun", "-np", "4", "romsM", "roms_wc13.in"), cwd=cwd))
    by_role = {f.role: f for f in cfg.files}
    assert list(by_role) == [
        "main",
        "varinfo",
        "stations",
        "floats",
        "biology",
        "sediment",
        "vegetation",
        "assimilation",
        "user",
    ]
    main = by_role["main"]
    assert main.path == PurePosixPath(cwd / "roms_wc13.in") and main.ref == "roms_wc13.in"
    assert by_role["varinfo"].active and by_role["varinfo"].exists
    assert by_role["varinfo"].parent == main.path
    assert by_role["assimilation"].active and by_role["assimilation"].ref == "i4dvar.in"
    for role in ("stations", "floats", "biology", "sediment", "vegetation", "user"):
        assert not by_role[role].active and not by_role[role].exists  # template placeholders
    assert set(cfg.parsed) == {"main", "assimilation"}
    assert cfg.parsed["assimilation"]["OBSname"] == "roms_obs.nc"


def test_wc13_facets(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    facets = _cfg(RunContext(cmd=("mpirun", "-np", "4", "romsM", "roms_wc13.in"), cwd=cwd)).facets
    assert facets.sim_start == "2004-01-03T00:00:00" and facets.sim_end == "2004-01-07T00:00:00"
    assert facets.ntasks == 4  # NtileI * NtileJ
    assert facets.grids is not None and len(facets.grids) == 1
    g = facets.grids[0]
    assert (g.type, g.dims, g.n_horizontal, g.n_vertical, g.dt_s) == (
        "structured",
        {"Lm": 54, "Mm": 53, "N": 30},
        2862,
        30,
        1800.0,
    )
    serial = _cfg(RunContext(cmd=("./romsS", "roms_wc13.in"), cwd=cwd)).facets
    assert serial.ntasks is None  # tiles are not MPI ranks in a serial/OpenMP build


def test_wc13_inputs_and_lineage(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    cfg = _cfg(RunContext(cmd=("romsM", "roms_wc13.in"), cwd=cwd))
    refs = ROMS.discover_inputs(cfg)
    roles = [r.role for r in refs]
    assert roles.count("frc") == 7
    assert set(roles) == {"grid", "ini", "bry", "frc", "obs"}  # clm/nudg/rivers switched off
    grid = next(r for r in refs if r.role == "grid")
    assert grid.path == PurePosixPath(cwd / "../../../roms_test/WC13/Data/wc13_grd.nc")
    assert grid.ref == "../../../roms_test/WC13/Data/wc13_grd.nc" and grid.grid == 1
    obs = next(r for r in refs if r.role == "obs")
    assert obs.direction == "inout" and obs.exists
    hints = ROMS.lineage_hints(cfg)
    assert [(h.type, h.path.name) for h in hints] == [("initialized_from", "wc13_ini.nc")]


def test_restart_hint(tmp_path: Path) -> None:
    text = (UPSTREAM / "roms_upwelling.in").read_text(encoding="utf-8")
    (tmp_path / "ocean.in").write_text(text.replace("NRREC == 0", "NRREC == -1"))
    _touch(tmp_path, "roms_ini.nc")
    cfg = _cfg(RunContext(cmd=("romsM", "ocean.in"), cwd=tmp_path))
    assert [h.type for h in ROMS.lineage_hints(cfg)] == ["restart_from"]


# --------------------------------------------------------------------- outputs


def test_outputs_are_only_files_the_run_wrote(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    _touch(cwd, "wc13_avg.nc")  # stale, from an earlier run
    cfg = _cfg(RunContext(cmd=("romsM", "roms_wc13.in"), cwd=cwd))
    _touch(cwd, "wc13_his.nc", "wc13_rst.nc", "roms_mod.nc")  # the run writes these
    outputs = ROMS.post_run(cfg, RunOutcome(exit_code=0)).outputs
    assert {(o.role, o.direction) for o in outputs} == {
        ("his", "out"),
        ("rst", "out"),
        ("mod", "out"),
        ("obs", "inout"),
    }


def test_split_history_is_a_fileset(tmp_path: Path) -> None:
    text = (UPSTREAM / "roms_upwelling.in").read_text(encoding="utf-8")
    (tmp_path / "ocean.in").write_text(text.replace("NDEFHIS == 0", "NDEFHIS == 10"))
    cfg = _cfg(RunContext(cmd=("romsM", "ocean.in"), cwd=tmp_path))
    _touch(tmp_path, "roms_his_0001.nc", "roms_his_0002.nc")
    (his,) = ROMS.post_run(cfg, RunOutcome(exit_code=0)).outputs
    assert (his.kind, his.path, his.pattern) == (
        "fileset",
        PurePosixPath(tmp_path),
        "roms_his_[0-9][0-9][0-9][0-9].nc",
    )


def test_cpp_options_from_the_log_decide_activity(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    _touch(cwd, "bioFasham.in")  # exists, so assumed active before the run
    cfg = _cfg(RunContext(cmd=("romsM", "roms_wc13.in"), cwd=cwd))
    assert next(f for f in cfg.files if f.role == "biology").active
    header = Event(type="roms.header", data={"cpp_options": ["I4DVAR", "WC13", "SOLVE3D"]})
    report = ROMS.post_run(cfg, RunOutcome(exit_code=0, events=(header,)))
    assert report.config_files is not None
    active = {f.role: f.active for f in report.config_files}
    assert active["biology"] is False and active["assimilation"] is True
    assert active["varinfo"] is True and active["main"] is True
    assert report.build is not None and report.build.build_options == ["I4DVAR", "SOLVE3D", "WC13"]
    assert report.build.info_source == "log"


# -------------------------------------------------------------- other layouts


def test_multigrid_dogbone(tmp_path: Path) -> None:
    cwd = tmp_path / "a" / "b" / "c"
    _place(cwd, {"ocean.in": "roms_dogbone_composite.in"})
    cfg = _cfg(RunContext(cmd=("romsM", "ocean.in"), cwd=cwd))
    assert cfg.facets.grids is not None and len(cfg.facets.grids) == 2
    assert [g.dims for g in cfg.facets.grids] == [{"Lm": 21, "Mm": 15, "N": 10}] * 2
    grids = {r.path.name: r.grid for r in ROMS.discover_inputs(cfg) if r.role == "grid"}
    assert grids == {"dogbone_grd_left.nc": 1, "dogbone_grd_right.nc": 2}
    assert any(r.role == "ngc" for r in ROMS.discover_inputs(cfg))  # nesting contacts


def test_nested_floats_behavior(tmp_path: Path) -> None:
    _place(
        tmp_path,
        {
            "ocean.in": "roms_upwelling.in",
            "ROMS/External/floats.in": "floats_upwelling.in",
            "behavior_oyster.in": "behavior_oyster.in",
            "ROMS/External/bio_Fennel.in": "bio_Fennel.in",
        },
    )
    cfg = _cfg(RunContext(cmd=("romsM", "ocean.in"), cwd=tmp_path))
    by_role = {f.role: f for f in cfg.files}
    assert by_role["floats_behavior"].parent == PurePosixPath(tmp_path / "ROMS/External/floats.in")
    assert by_role["floats_behavior"].exists and by_role["biology"].exists
    assert {"main", "floats", "floats_behavior", "biology"} <= set(cfg.parsed)


def test_stdin_script(tmp_path: Path) -> None:
    _place(tmp_path, {"ocean.in": "roms_upwelling.in"})
    ctx = RunContext(cmd=("romsM",), cwd=tmp_path, stdin=tmp_path / "ocean.in")
    cfg = _cfg(ctx)
    main = cfg.files[0]
    assert (main.role, main.source, main.ref) == ("main", "stdin", None)
    assert cfg.parsed["main"]["Lm"] == 41
    assert_adapter_contract(ROMS, ctx)


def test_coupled_inlet_test(tmp_path: Path) -> None:
    _place(
        tmp_path,
        {
            "coupling.in": "coupling_inlet_test.in",
            "ROMS/External/roms_inlet_test.in": "roms_inlet_test.in",
        },
    )
    ctx = RunContext(cmd=("mpirun", "coawstM", "coupling.in"), cwd=tmp_path)
    cfg = _cfg(ctx)
    by_role = {f.role: f for f in cfg.files}
    assert by_role["coupling"].ref == "coupling.in"
    assert by_role["main"].parent == by_role["coupling"].path and by_role["main"].exists
    assert by_role["waves"].adapter == "swan" and not by_role["waves"].active
    assert "varinfo" in by_role  # the ocean script's own tree is walked
    assert {"coupling", "main"} <= set(cfg.parsed)
    assert cfg.parsed["coupling"]["Nmodels"] == 2
    assert_adapter_contract(ROMS, ctx)


def test_cycles_and_garbage_do_not_break(tmp_path: Path) -> None:
    (tmp_path / "ocean.in").write_text("Ngrids = 1\nFPOSNAM = ocean.in\nSPOSNAM = junk.in\n")
    (tmp_path / "junk.in").write_bytes(os.urandom(4096))
    ctx = RunContext(cmd=("romsM", "ocean.in"), cwd=tmp_path)
    cfg = _cfg(ctx)
    assert [f.role for f in cfg.files] == ["main", "stations", "floats"]
    assert cfg.facets.grids is None  # no Lm/Mm/N
    assert_adapter_contract(ROMS, ctx)


# ----------------------------------------------------------------- end to end


@pytest.mark.skipif(sys.platform == "win32", reason="needs a shell script")
def test_recorded_wc13_run(tmp_path: Path) -> None:
    cwd = _wc13(tmp_path)
    model = cwd / "romsM"
    model.write_text("#!/bin/sh\nprintf 'CDF\\001' > wc13_his.nc\necho model output\n")
    model.chmod(0o755)
    store = FileStore(tmp_path / "store")
    result = lifecycle.run(
        ["./romsM", "roms_wc13.in"],
        store=store,
        project="wc13",
        adapters=load_adapters(),
        cwd=cwd,
        environ={},
    )
    assert result.exit_code == 0 and result.record is not None
    (record,) = store.iter_runs()
    assert record.model.adapter == "roms"
    errors = [e.message for e in Draft202012Validator(SCHEMA).iter_errors(record.to_dict())]
    assert errors == []
    assert record.config is not None
    main = record.config.files[0]
    assert main.blob is not None
    assert store.read_blob(main.blob) == (UPSTREAM / "roms_wc13.in").read_bytes()  # verbatim
    assert record.inputs is not None and all(r.fingerprint for r in record.inputs if r.exists)
    assert record.outputs is not None
    assert {o.role for o in record.outputs} == {"his", "obs"}
    assert record.lineage is None or all(link.path for link in record.lineage)
