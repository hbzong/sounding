# SPDX-License-Identifier: Apache-2.0
"""ROMS stdout parser and post-run refinement, against real ROMS 4.3 logs.

The logs in ``tests/fixtures/roms/logs/`` come from building ROMS (commit 45c8a58) and
running the UPWELLING case on a Linux cluster: serial, MPI (4 ranks), a blow-up (DT
raised to 6000 s) and an input error (missing varinfo file). See the fixtures README.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import Event, Metric, ParsedConfig, RunContext, RunOutcome
from sounding.adapters.roms import RomsAdapter
from sounding.adapters.roms.log import RomsLogParser
from sounding.adapters.testing import assert_adapter_contract
from sounding.core import lifecycle
from sounding.core.models import Status
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "tests" / "fixtures" / "roms" / "logs"
UPSTREAM = ROOT / "tests" / "fixtures" / "roms" / "upstream"
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
YEAR1 = datetime(1, 1, 1)  # noqa: DTZ001 (model time; UPWELLING has TIME_REF = 0)
ROMS = RomsAdapter()


def _lines(name: str) -> list[str]:
    return (LOGS / f"upwelling_{name}.stdout").read_text(encoding="utf-8").splitlines()


def _parse(name: str, time_ref: datetime | None = YEAR1) -> list[Metric | Event]:
    parser = RomsLogParser(time_ref=time_ref)
    out: list[Metric | Event] = []
    for line in _lines(name):
        out += parser.feed(line)
    return out + parser.close()


def _events(records: list[Metric | Event], kind: str) -> list[Event]:
    return [r for r in records if isinstance(r, Event) and r.type == kind]


def _metrics(records: list[Metric | Event], name: str) -> list[Metric]:
    return [r for r in records if isinstance(r, Metric) and r.name == name]


# ------------------------------------------------------------------ the parser


def test_serial_header() -> None:
    (header,) = _events(_parse("serial"), "roms.header")
    data: dict[str, Any] = header.data or {}
    assert data["version"] == "4.3"
    assert data["repository"] == "https://github.com/myroms/roms.git"
    assert data["revision"] == "45c8a58c9d70a45ecf7b87938b599dabbedf0e3b"
    assert data["compiler"] == "gfortran" and "-O3" in data["compiler_flags"]
    assert data["header_file"] == "upwelling.h"
    assert data["grids"] == [{"grid": 1, "Lm": 41, "Mm": 80, "N": 16}]
    assert (data["threads"], data["tiling"]) == (1, [1, 1])
    assert data["output_files"]["history"] == "roms_his.nc"
    options = data["cpp_options"]
    assert len(options) == 33 and {"UPWELLING", "ANA_GRID", "ANA_INITIAL", "SOLVE3D"} <= set(
        options
    )
    assert "NONLIN_EOS" not in options and "RST_SINGLE" not in options  # "!" = switched off


def test_serial_energy_table() -> None:
    records = _parse("serial")
    ke = _metrics(records, "kinetic_energy")
    assert len(ke) == 289 and [m.step for m in ke[:2]] == [0, 1]
    assert (ke[0].value, ke[0].model_time_s) == (0.0, 0.0)
    assert (ke[-1].step, ke[-1].value, ke[-1].model_time_s) == (288, 5.413282e-04, 86400.0)
    assert _metrics(records, "net_volume")[0].value == 3.884376e11
    speed = _metrics(records, "max_speed")
    assert len(speed) == 289 and speed[-1].value == 1.624947e-01
    assert len([r for r in records if isinstance(r, Metric)]) == 289 * 8


def test_serial_events() -> None:
    records = _parse("serial")
    created = [e.data["path"] for e in _events(records, "file_create") if e.data]
    assert created == ["roms_his.nc", "roms_avg.nc", "roms_dia.nc", "roms_rst.nc"]
    (timing,) = _events(records, "timing")
    assert timing.grid == 1 and timing.data is not None
    regions = timing.data["regions_s"]
    assert regions["Model 2D kernel"] == 4.854 and len(regions) == 19
    assert len(_events(records, "roms.done")) == 1
    assert _events(records, "roms.wall_clock")[0].data == {"seconds": 14}
    assert not _events(records, "blowup") and not _events(records, "fatal")


def test_mpi_header() -> None:
    (header,) = _events(_parse("mpi"), "roms.header")
    data = header.data or {}
    assert (data["nodes"], data["tiling"]) == (4, [2, 2]) and "threads" not in data
    assert "MPI" in data["cpp_options"]


def test_blowup() -> None:
    records = _parse("blowup")
    (blowup,) = _events(records, "blowup")
    assert (blowup.step, blowup.model_time_s) == (1, 6000.0)
    assert blowup.message == "KEchar =      NaN, PEchar =      NaN"
    step1 = [m for m in records if isinstance(m, Metric) and m.step == 1]
    nan = [m.name for m in step1 if m.nonfinite == "nan"]
    assert nan == ["kinetic_energy", "potential_energy", "total_energy", "net_volume"]
    assert not _events(records, "fatal")  # "Found Error: 1" is the blow-up itself
    assert not _events(records, "roms.done")


def test_input_error_is_fatal() -> None:
    (fatal,) = _events(_parse("missing_varinfo"), "fatal")
    assert fatal.message == (
        "YAML_TREE_CREATE - Unable to open input YAML file: ROMS/External/no_such_varinfo.yaml"
    )
    assert fatal.data == {
        "exit_flag": 5,
        "line": 410,
        "source": "ROMS/Utility/yaml_parser.F, yaml_tree_create",
    }


def test_without_time_reference() -> None:
    ke = _metrics(_parse("serial", time_ref=None), "kinetic_energy")
    assert all(m.model_time_s is None for m in ke) and ke[-1].step == 288


def test_records_validate_against_the_schema() -> None:
    validators = {
        kind: Draft202012Validator(
            {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{kind}"}
        )
        for kind in ("metric", "event")
    }
    for name in ("serial", "mpi", "blowup", "missing_varinfo"):
        for record in _parse(name):
            kind = "metric" if isinstance(record, Metric) else "event"
            assert list(validators[kind].iter_errors(record.to_dict())) == [], record


# ---------------------------------------------------------- adapter, post-run


def _upwelling_dir(tmp_path: Path) -> Path:
    shutil.copyfile(UPSTREAM / "roms_upwelling.in", tmp_path / "ocean.in")
    varinfo = tmp_path / "ROMS" / "External" / "varinfo.yaml"
    varinfo.parent.mkdir(parents=True)
    shutil.copyfile(UPSTREAM / "varinfo.yaml", varinfo)
    return tmp_path


def _cfg(ctx: RunContext) -> ParsedConfig:
    files = ROMS.discover_config(ctx)
    for f in files:
        if f.path is not None:
            f.exists = Path(f.path).is_file()
    return ROMS.parse_config(ctx, files)


def _outcome(name: str, exit_code: int) -> RunOutcome:
    events = tuple(r for r in _parse(name) if isinstance(r, Event))
    return RunOutcome(exit_code=exit_code, events=events)


def test_contract_with_real_log(tmp_path: Path) -> None:
    ctx = RunContext(cmd=("romsS",), cwd=_upwelling_dir(tmp_path), stdin=tmp_path / "ocean.in")
    assert_adapter_contract(ROMS, ctx, sample_logs={"stdout": _lines("serial")})
    assert_adapter_contract(ROMS, ctx, sample_logs={"stdout": _lines("blowup")}, exit_code=1)


def test_post_run_from_header(tmp_path: Path) -> None:
    ctx = RunContext(cmd=("romsS",), cwd=_upwelling_dir(tmp_path), stdin=tmp_path / "ocean.in")
    cfg = _cfg(ctx)
    assert {r.role for r in ROMS.discover_inputs(cfg)} == {"grid", "ini"}  # before the run
    for name in ("roms_his.nc", "roms_avg.nc", "roms_dia.nc", "roms_rst.nc"):
        (tmp_path / name).write_bytes(b"CDF\x01")
    report = ROMS.post_run(cfg, _outcome("serial", 0))
    assert report.inputs == []  # ANA_GRID and ANA_INITIAL: nothing was read
    assert report.build is not None and report.build.source is not None
    assert report.build.source.revision == "45c8a58c9d70a45ecf7b87938b599dabbedf0e3b"
    assert report.build.source.version == "4.3" and report.build.info_source == "log"
    assert report.build.compiler is not None and report.build.compiler.name == "gfortran"
    assert report.build.build_options is not None and "UPWELLING" in report.build.build_options
    assert report.config_files is not None
    active = {f.role for f in report.config_files if f.active}
    assert active == {"main", "varinfo"}  # no STATIONS, FLOATS, biology, ... in this build
    assert {o.role for o in report.outputs} == {"his", "avg", "dia", "rst"}


def test_post_run_ntasks(tmp_path: Path) -> None:
    cwd = _upwelling_dir(tmp_path)
    mpi = _cfg(RunContext(cmd=("mpirun", "-np", "4", "romsM", "ocean.in"), cwd=cwd))
    report = ROMS.post_run(mpi, _outcome("mpi", 0))
    assert report.facets is not None and report.facets.ntasks == 4
    serial = _cfg(RunContext(cmd=("romsS",), cwd=cwd, stdin=cwd / "ocean.in"))
    report = ROMS.post_run(serial, _outcome("serial", 0))
    assert report.facets is None or report.facets.ntasks is None


def test_log_reported_files_become_outputs(tmp_path: Path) -> None:
    cwd = _upwelling_dir(tmp_path)
    cfg = _cfg(RunContext(cmd=("romsS",), cwd=cwd, stdin=cwd / "ocean.in"))
    (cwd / "roms_his.nc").write_bytes(b"CDF\x01")
    before = cfg.state["outputs_before"]
    before[str(cwd / "roms_his.nc")] = (cwd / "roms_his.nc").stat().st_mtime_ns  # "stale"
    outputs = ROMS.post_run(cfg, _outcome("serial", 0)).outputs
    (his,) = outputs
    assert (his.role, his.source) == ("history", "log")  # from DEF_HIS_NF90 in the log


# ------------------------------------------------------------------ end to end


def _replaying_model(cwd: Path, log: str, exit_code: int) -> Path:
    """A stand-in executable that prints a real ROMS log and writes ROMS's outputs."""
    model = cwd / "romsS"
    model.write_text(
        "#!/bin/sh\n"
        "for f in roms_his.nc roms_avg.nc roms_dia.nc roms_rst.nc; do\n"
        "  printf 'CDF\\001' > $f\n"
        "done\n"
        f"cat '{LOGS / f'upwelling_{log}.stdout'}'\n"
        f"exit {exit_code}\n"
    )
    model.chmod(0o755)
    return model


@pytest.mark.skipif(sys.platform == "win32", reason="needs a shell script")
@pytest.mark.parametrize(
    ("log", "exit_code", "status"),
    [
        ("serial", 0, Status.FINISHED),
        ("blowup", 1, Status.BLOWUP),
        ("missing_varinfo", 1, Status.FAILED),
    ],
)
def test_recorded_run(tmp_path: Path, log: str, exit_code: int, status: Status) -> None:
    cwd = _upwelling_dir(tmp_path)
    _replaying_model(cwd, log, exit_code)
    store = FileStore(tmp_path / "store")
    result = lifecycle.run(
        ["./romsS", "ocean.in"],
        store=store,
        project="upwelling",
        adapters=[ROMS],
        cwd=cwd,
        environ={},
    )
    assert result.exit_code == exit_code
    (record,) = store.iter_runs()
    assert record.status is status
    assert list(Draft202012Validator(SCHEMA).iter_errors(record.to_dict())) == []
    run_dir = store.run_dir("upwelling", record.run_id)
    if status is Status.BLOWUP:
        assert record.status_detail is not None
        assert (record.status_detail.step, record.status_detail.model_time_s) == (1, 6000.0)
    if status is Status.FAILED:
        assert record.status_detail is not None
        assert "no_such_varinfo.yaml" in (record.status_detail.message or "")
    if log == "serial":
        metrics = (run_dir / "metrics.jsonl").read_text().splitlines()
        assert len(metrics) == 289 * 8
        assert record.build is not None and record.build.build_options is not None
        assert record.inputs is None  # analytical grid and initial conditions
        assert record.outputs is not None and len(record.outputs) == 4
