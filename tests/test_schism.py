# SPDX-License-Identifier: Apache-2.0
"""SCHISM adapter, on a real run directory (QuarterAnnulus) and real SCHISM logs."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import Event, Metric, ParsedConfig, RunContext, RunOutcome
from sounding.adapters.schism import SchismAdapter, SchismCombineAdapter
from sounding.adapters.schism.adapter import build_options, output_group, source_info
from sounding.adapters.schism.combine import iteration
from sounding.adapters.schism.log import ConsoleParser, MirrorParser
from sounding.adapters.testing import assert_adapter_contract
from sounding.core import lifecycle
from sounding.core.models import RunRecord, Status
from sounding.core.registry import load_adapters, select_adapter
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "schism"
CASE, LOGS = FIX / "quarter_annulus", FIX / "logs"
EXE_NAME = "pschism_BLD_STANDALONE_SH_MEM_COMM_BUILD_TOOLS_TVD-VL"
SCHISM = SchismAdapter()

#: ``outputs/`` of the finished QuarterAnnulus run (4 compute ranks, 4 scribes,
#: hotstarts every 576 steps, 5 daily stacks), minus logs.
FINISHED_OUTPUTS = (
    [
        f"{v}_{n}.nc"
        for v in ("out2d", "horizontalVelX", "horizontalVelY", "zCoordinates")
        for n in range(1, 6)
    ]
    + [f"hotstart_{r:06d}_{s}.nc" for r in range(4) for s in (576, 1152)]
    + [f"{p}_{r:06d}" for p in ("local_to_global", "maxdahv", "maxelev") for r in range(4)]
    + ["staout.nc", "param.out.nml", "total.out", "total_TR.out", "JCG.out", "global_to_local.prop"]
)
LOG_FILES = ["mirror.out", "mirror.out.scribe", "fatal.error"] + [
    f"nonfatal_{r:06d}" for r in range(4)
]


def _lines(name: str) -> list[str]:
    return (LOGS / name).read_text(encoding="utf-8").splitlines()


def _run_dir(tmp_path: Path) -> Path:
    cwd = tmp_path / "run"
    shutil.copytree(CASE, cwd)
    (cwd / "outputs").mkdir()
    exe = tmp_path / "bin" / EXE_NAME
    exe.parent.mkdir()
    exe.write_bytes(b"\x7fELF" + b"\x00" * 64 + (FIX / "pschism_version_slice.bin").read_bytes())
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return cwd


def _ctx(cwd: Path, *, mode: str = "run") -> RunContext:
    exe = cwd.parent / "bin" / EXE_NAME
    return RunContext(cmd=("mpirun", "-np", "8", str(exe), "4"), cwd=cwd, mode=mode)  # type: ignore[arg-type]


def _cfg(ctx: RunContext) -> ParsedConfig:
    return SCHISM.parse_config(ctx, SCHISM.discover_config(ctx))


def _write_outputs(cwd: Path, names: list[str]) -> None:
    for name in names:
        (cwd / "outputs" / name).write_bytes(b"x")


# ------------------------------------------------------------------ detection


def test_detect_and_registry(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    ctx = _ctx(cwd)
    assert SCHISM.detect(ctx) == 0.95
    assert select_adapter(ctx, load_adapters()).name == "schism"
    assert (
        SCHISM.detect(RunContext(cmd=("mpirun", "-np", "4", "romsM", "ocean.in"), cwd=tmp_path))
        == 0.0
    )
    # ingest without a command: the run directory decides
    assert SCHISM.detect(RunContext(cmd=(), cwd=cwd, mode="ingest")) == 0.8


def test_contract(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    assert_adapter_contract(
        SCHISM,
        _ctx(cwd),
        sample_logs={
            "mirror": _lines("finished.mirror.out"),
            "stdout": _lines("too_few_scribes.stdout"),
            "stderr": _lines("bctides_format.stderr"),
        },
    )


# ------------------------------------------------------------------ pre-run


def test_config_files_and_parsed(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    cfg = _cfg(_ctx(cwd))
    by_role = {f.role: f for f in cfg.files}
    assert list(by_role) == ["main", "tides", "vgrid", "stations"]
    assert all(f.active and f.exists for f in cfg.files)  # iout_sta = 1
    assert by_role["main"].ref == "param.nml"
    assert cfg.parsed["main"]["CORE"]["dt"] == 300.0
    assert cfg.parsed["main"]["OPT"]["ihot"] == 0


def test_station_file_inactive_when_switched_off(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    param = cwd / "param.nml"
    param.write_text(param.read_text().replace("iout_sta = 1", "iout_sta = 0"))
    by_role = {f.role: f for f in _cfg(_ctx(cwd)).files}
    assert by_role["stations"].active is False


def test_module_namelist_activity_from_executable_name(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    shutil.copy(FIX / "upstream" / "sediment.nml", cwd)
    shutil.copy(FIX / "upstream" / "wwminput.nml", cwd)
    wwm = cwd.parent / "bin" / "pschism_WWM_TVD-VL"
    wwm.write_bytes(b"")
    wwm.chmod(0o755)
    cfg = _cfg(RunContext(cmd=("mpirun", "-np", "8", str(wwm), "4"), cwd=cwd))
    by_role = {f.role: f for f in cfg.files}
    assert by_role["waves"].active is True and by_role["sediment"].active is False
    assert "PROC" in cfg.parsed["waves"] and "SED_OPT" in cfg.parsed["sediment"]


def test_facets(tmp_path: Path) -> None:
    facets = _cfg(_ctx(_run_dir(tmp_path))).facets
    assert facets.sim_start == "2000-02-01T00:00:00Z"
    assert facets.sim_end == "2000-02-06T00:00:00Z"  # rnday = 5
    assert facets.ntasks == 8
    (grid,) = facets.grids or []
    assert grid.type == "unstructured"
    assert grid.dims == {"nodes": 130, "elements": 108, "levels": 2}  # as mirror.out reports
    assert (grid.n_horizontal, grid.n_vertical, grid.dt_s) == (130, 2, 300.0)


def test_sim_start_time_zone(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    param = cwd / "param.nml"
    text = param.read_text().replace("utc_start = 0 ", "utc_start = 8 ")
    param.write_text(text.replace("start_hour = 0 ", "start_hour = 6.5 "))
    facets = _cfg(_ctx(cwd)).facets
    assert facets.sim_start == "2000-02-01T06:30:00-08:00"  # utc_start: hours behind UTC


def test_inputs(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    (cwd / "albedo.gr3").write_text("x")  # an extra property map SCHISM reads by name
    (cwd / "hotstart.nc").write_text("x")  # left over; ihot = 0 → not read
    refs = SCHISM.discover_inputs(_cfg(_ctx(cwd)))
    assert [(r.role, r.ref, r.exists) for r in refs] == [
        ("hgrid", "hgrid.gr3", True),
        ("drag", "drag.gr3", True),  # nchi = 0
        ("albedo.gr3", "albedo.gr3", True),
    ]


def test_restart_inputs_and_hint(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    param = cwd / "param.nml"
    param.write_text(param.read_text().replace("ihot = 0", "ihot = 2"))
    (cwd / "hotstart.nc").write_text("x")
    cfg = _cfg(_ctx(cwd))
    assert ("hotstart", True) in [(r.role, r.exists) for r in SCHISM.discover_inputs(cfg)]
    (hint,) = SCHISM.lineage_hints(cfg)
    assert (hint.type, hint.path, hint.role) == ("restart_from", cwd / "hotstart.nc", "hotstart")
    param.write_text(param.read_text().replace("ihot = 2", "ihot = 1"))
    (hint,) = SCHISM.lineage_hints(_cfg(_ctx(cwd)))
    assert hint.type == "initialized_from"  # ihot = 1 resets the clock: a new run


def test_build_options_from_executable_names() -> None:
    assert build_options(EXE_NAME) == [
        "BLD_STANDALONE",
        "SH_MEM_COMM",
        "BUILD_TOOLS",
        "TVD_LIM=VL",
    ]
    assert build_options("pschism_WWM_SED_PREC_EVAP_GOTM_TVD-SB") == [
        "USE_WWM",
        "USE_SED",
        "PREC_EVAP",
        "USE_GOTM",
        "TVD_LIM=SB",
    ]
    assert build_options("pschism_pleiades_ICM_TVD-VL") == ["USE_ICM", "TVD_LIM=VL"]
    assert build_options("pschism") == []


def test_build_info_reads_version_from_executable(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    build = SCHISM.build_info(_cfg(_ctx(cwd)))
    assert build.executable is not None and build.executable.path.name == EXE_NAME
    assert build.source is not None
    assert (build.source.version, build.source.revision) == ("develop", "a47e799a")
    assert build.build_options == ["BLD_STANDALONE", "SH_MEM_COMM", "BUILD_TOOLS", "TVD_LIM=VL"]
    assert build.info_source == "executable"


def test_source_info_absent_or_unreadable(tmp_path: Path) -> None:
    plain = tmp_path / "pschism_TVD-VL"
    plain.write_bytes(b"\x7fELF no version here")
    assert source_info(plain) is None
    assert source_info(tmp_path / "missing") is None


# ------------------------------------------------------------------ logs


def _feed(parser: MirrorParser | ConsoleParser, lines: list[str]) -> list[Metric | Event]:
    out: list[Metric | Event] = []
    for line in lines:
        out += parser.feed(line)
    return out + parser.close()


def test_mirror_finished_run() -> None:
    records = _feed(MirrorParser(), _lines("finished.mirror.out"))
    metrics = [r for r in records if isinstance(r, Metric)]
    events = [r for r in records if isinstance(r, Event)]
    first = [m for m in metrics if m.step == 1]
    assert [(m.name, m.model_time_s) for m in first] == [
        ("eta_abs_sum", 300.0),
        ("eta_abs_mean", 300.0),
    ]
    assert first[0].value == pytest.approx(3.1245773706661685e-2)
    assert {m.step for m in metrics} == {1, 2, 3, 576, 1438, 1439, 1440}
    assert [e.type for e in events] == ["schism.grid", "schism.hotstart", "finished"]
    grid, hot, done = events
    assert grid.data == {"elements": 108, "nodes": 130, "sides": 237, "levels": 2}
    assert (hot.step, hot.model_time_s) == (576, 172800.0)
    assert done.message is not None and done.message.startswith("Run completed successfully")


def test_mirror_without_solver_line_still_reports_progress() -> None:
    records = MirrorParser().feed("TIME STEP=           7;  TIME=          2100.000000")
    assert records == [Metric(name="model_time_s", value=2100.0, step=7, model_time_s=2100.0)]


def test_mirror_of_failed_and_hung_runs_has_no_end() -> None:
    for name in ("too_few_scribes.mirror.out", "hang_missing_hotstart.mirror.out"):
        records = _feed(MirrorParser(), _lines(name))
        assert "finished" not in [r.type for r in records if isinstance(r, Event)]


def test_console_abort_once_for_all_ranks() -> None:
    events = _feed(ConsoleParser(), _lines("too_few_scribes.stdout"))
    (fatal,) = events
    assert isinstance(fatal, Event) and fatal.type == "fatal"
    assert fatal.message == (
        "INIT: Too few scribes (2).  Please specify atleast equal to number of output variables (4)"
    )
    (fatal,) = _feed(ConsoleParser(), _lines("dynamic_nf.stdout"))
    assert isinstance(fatal, Event) and fatal.message == "Dynamic NF need start_hour=0"


def test_console_fortran_runtime_error() -> None:
    (fatal,) = _feed(ConsoleParser(), _lines("bctides_format.stderr"))
    assert isinstance(fatal, Event) and fatal.type == "fatal"
    assert fatal.message == "Fortran runtime error: Bad integer for item 1 in list input"
    assert fatal.data == {"source": "schism_init.F90:2671"}


def test_console_ignores_mpi_noise() -> None:
    assert _feed(ConsoleParser(), _lines("too_few_scribes.stderr")) == []


# ------------------------------------------------------------------ post-run


def test_output_groups() -> None:
    groups = {output_group(n) for n in FINISHED_OUTPUTS}
    assert ("hotstart", "hotstart_[0-9]*_576.nc") in groups
    assert ("hotstart", "hotstart_[0-9]*_1152.nc") in groups
    assert ("out2d", "out2d_[0-9]*.nc") in groups
    assert ("horizontalvelx", "horizontalVelX_[0-9]*.nc") in groups
    assert ("local_to_global", "local_to_global_[0-9]*") in groups
    assert ("maxelev", "maxelev_[0-9]*") in groups
    assert ("staout.nc", None) in groups
    assert output_group("schout_000003_2.nc") == ("schout", "schout_[0-9]*_[0-9]*.nc")


def test_post_run_outputs_finished(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    _write_outputs(cwd, ["out2d_1.nc", "maxelev_000000"])  # left over from an earlier run
    cfg = _cfg(_ctx(cwd))
    for name in ["out2d_1.nc", "maxelev_000000"]:
        os.utime(cwd / "outputs" / name, ns=(0, 0))  # rewritten by this run
    _write_outputs(cwd, [n for n in FINISHED_OUTPUTS if n not in ("out2d_1.nc", "maxelev_000000")])
    _write_outputs(cwd, [n for n in LOG_FILES if n != "fatal.error"])
    (cwd / "outputs" / "fatal.error").write_text("")  # a clean run leaves it empty
    report = SCHISM.post_run(cfg, RunOutcome(exit_code=0))
    got = {(r.role, r.kind, r.pattern or Path(r.path).name) for r in report.outputs}
    assert got == {
        ("out2d", "fileset", "out2d_[0-9]*.nc"),
        ("horizontalvelx", "fileset", "horizontalVelX_[0-9]*.nc"),
        ("horizontalvely", "fileset", "horizontalVelY_[0-9]*.nc"),
        ("zcoordinates", "fileset", "zCoordinates_[0-9]*.nc"),
        ("hotstart", "fileset", "hotstart_[0-9]*_576.nc"),
        ("hotstart", "fileset", "hotstart_[0-9]*_1152.nc"),
        ("local_to_global", "fileset", "local_to_global_[0-9]*"),
        ("maxdahv", "fileset", "maxdahv_[0-9]*"),
        ("maxelev", "fileset", "maxelev_[0-9]*"),
        ("staout.nc", None, "staout.nc"),
        ("param.out.nml", None, "param.out.nml"),
        ("total.out", None, "total.out"),
        ("total_tr.out", None, "total_TR.out"),
        ("jcg.out", None, "JCG.out"),
        ("global_to_local.prop", None, "global_to_local.prop"),
    }
    assert report.events == []
    assert report.facets is None  # Cartesian grid: no bbox


def test_post_run_skips_untouched_leftovers(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    _write_outputs(cwd, ["out2d_1.nc", "hotstart_000000_576.nc"])
    cfg = _cfg(_ctx(cwd))
    _write_outputs(cwd, ["out2d_2.nc"])
    report = SCHISM.post_run(cfg, RunOutcome(exit_code=0))
    assert [(r.role, r.pattern) for r in report.outputs] == [("out2d", "out2d_[0-9]*.nc")]


def test_post_run_ingest_counts_every_output(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    _write_outputs(cwd, ["out2d_1.nc", "hotstart_000000_576.nc"])
    report = SCHISM.post_run(_cfg(_ctx(cwd, mode="ingest")), RunOutcome(exit_code=None))
    assert {r.role for r in report.outputs} == {"out2d", "hotstart"}


def test_post_run_fatal_error_file(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    cfg = _cfg(_ctx(cwd))
    shutil.copy(LOGS / "too_few_scribes.fatal.error", cwd / "outputs" / "fatal.error")
    (fatal,) = SCHISM.post_run(cfg, RunOutcome(exit_code=1)).events
    assert fatal.type == "fatal" and fatal.message is not None
    assert fatal.message.startswith("INIT: Too few scribes (2).")
    assert fatal.data == {"source": "fatal.error"}
    # stdout already reported it: not repeated
    stdout = tuple(e for e in _feed(ConsoleParser(), _lines("too_few_scribes.stdout")))
    assert SCHISM.post_run(cfg, RunOutcome(exit_code=1, events=stdout)).events == []  # type: ignore[arg-type]


def test_post_run_ignores_stale_fatal_error(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    shutil.copy(LOGS / "dynamic_nf.fatal.error", cwd / "outputs" / "fatal.error")
    cfg = _cfg(_ctx(cwd))  # SCHISM never got far enough to replace it
    assert SCHISM.post_run(cfg, RunOutcome(exit_code=1)).events == []


def test_post_run_bbox_for_lon_lat_grid(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    lines = (cwd / "hgrid.gr3").read_text().splitlines()
    np_ = int(lines[1].split()[1])
    ll = lines[:2]
    for row in lines[2 : 2 + np_]:  # scale the Cartesian mesh into degrees
        i, x, y, z = row.split()[:4]
        ll.append(f"{i} {float(x) / 1e5 - 75:.6f} {float(y) / 1e5 + 35:.6f} {z}")
    (cwd / "hgrid.ll").write_text("\n".join(ll + lines[2 + np_ :]) + "\n")
    report = SCHISM.post_run(_cfg(_ctx(cwd)), RunOutcome(exit_code=0))
    assert report.facets is not None and report.facets.bbox is not None
    bbox = report.facets.bbox
    assert -75 <= bbox.west < bbox.east <= -73 and 35 <= bbox.south < bbox.north <= 37
    json.dumps(bbox.__dict__)


# ------------------------------------------------------------------ end to end

SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))

#: Stands in for pschism: replays a real mirror.out into outputs/ line by line (as
#: SCHISM flushes it every step) and writes the run's output file names.
REPLAY = """#!{python}
import pathlib, sys, time
src, outputs = pathlib.Path({log!r}), pathlib.Path("outputs")
with open(outputs / "mirror.out", "w") as fh:
    for line in src.read_text().splitlines(keepends=True):
        fh.write(line)
        fh.flush()
(outputs / "fatal.error").write_text({fatal!r})
for name in {names!r}:
    (outputs / name).write_bytes(b"x")
time.sleep(0.3)
sys.exit({code})
"""


def _replaying_exe(cwd: Path, log: str, *, fatal: str = "", code: int = 0) -> Path:
    exe = cwd.parent / "bin" / "pschism_TVD-VL"
    exe.write_text(
        REPLAY.format(
            python=sys.executable,
            log=str(LOGS / log),
            fatal=fatal,
            names=["out2d_1.nc", "hotstart_000000_576.nc", "hotstart_000001_576.nc"],
            code=code,
        )
    )
    exe.chmod(0o755)
    return exe


def _valid(record: RunRecord) -> RunRecord:
    assert list(Draft202012Validator(SCHEMA).iter_errors(record.to_dict())) == []
    return record


def test_run_finished_with_live_mirror(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    exe = _replaying_exe(cwd, "finished.mirror.out")
    store = FileStore(tmp_path / "store")
    result = lifecycle.run(
        [str(exe), "4"], store=store, project="qa", adapters=load_adapters(), cwd=cwd
    )
    assert result.exit_code == 0
    record = _valid(result.record)  # type: ignore[arg-type]
    assert record.status is Status.FINISHED and record.model.adapter == "schism"
    assert record.build is not None and record.build.build_options == ["TVD_LIM=VL"]
    assert {(o.role, o.pattern) for o in record.outputs or []} == {
        ("out2d", "out2d_[0-9]*.nc"),
        ("hotstart", "hotstart_[0-9]*_576.nc"),
    }
    counts = {o.pattern: o.count for o in record.outputs or []}
    assert counts == {"out2d_[0-9]*.nc": 1, "hotstart_[0-9]*_576.nc": 2}
    run_dir = store.run_dir("qa", record.run_id)
    metrics = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert {m["step"] for m in metrics} == {1, 2, 3, 576, 1438, 1439, 1440}
    assert all("time" in m for m in metrics)  # read live, stamped by the core
    roles = [entry.role for entry in record.logs or []]
    assert "mirror" in roles


def test_run_fatal_error_with_exit_zero_is_failed(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    fatal = (LOGS / "too_few_scribes.fatal.error").read_text()
    exe = _replaying_exe(cwd, "too_few_scribes.mirror.out", fatal=fatal, code=0)
    result = lifecycle.run(
        [str(exe), "2"],
        store=FileStore(tmp_path / "store"),
        project="qa",
        adapters=load_adapters(),
        cwd=cwd,
    )
    assert result.exit_code == 0  # the model's own exit code, always
    record = _valid(result.record)  # type: ignore[arg-type]
    assert record.status is Status.FAILED
    assert record.status_detail is not None and record.status_detail.message is not None
    assert record.status_detail.message.startswith("INIT: Too few scribes (2).")


def _ingest(tmp_path: Path, mirror: str, **kwargs: object) -> RunRecord:
    cwd = _run_dir(tmp_path)
    shutil.copy(LOGS / mirror, cwd / "outputs" / "mirror.out")
    return _valid(
        lifecycle.ingest(
            cwd,
            store=FileStore(tmp_path / "store"),
            project="qa",
            adapters=load_adapters(),
            **kwargs,  # type: ignore[arg-type]
        )
    )


def test_ingest_finished(tmp_path: Path) -> None:
    record = _ingest(tmp_path, "finished.mirror.out")
    assert record.model.adapter == "schism"  # chosen from the directory alone
    assert record.status is Status.FINISHED  # "Run completed successfully", no exit code


def test_ingest_failed_from_saved_stdout(tmp_path: Path) -> None:
    stdout = tmp_path / "schism.out"
    shutil.copy(LOGS / "too_few_scribes.stdout", stdout)
    record = _ingest(tmp_path, "too_few_scribes.mirror.out", logs={"stdout": stdout})
    assert record.status is Status.FAILED
    assert record.status_detail is not None and record.status_detail.message is not None
    assert "Too few scribes" in record.status_detail.message


def test_ingest_hung_run_has_no_normal_end(tmp_path: Path) -> None:
    record = _ingest(tmp_path, "hang_missing_hotstart.mirror.out")
    assert record.status is Status.FAILED
    assert record.status_detail is not None
    assert record.status_detail.message == "exit code unknown and the logs show no normal end"


def test_mirror_restart_event() -> None:
    records = _feed(MirrorParser(), _lines("restart.mirror.out"))
    events = [r for r in records if isinstance(r, Event)]
    assert [e.type for e in events] == [
        "schism.grid",
        "schism.restart",
        "finished",
    ]
    restart = events[1]
    assert (restart.step, restart.model_time_s) == (576, 172800.0)
    steps = sorted({r.step for r in records if isinstance(r, Metric)})
    assert steps[0] == 577  # continues the earlier run's clock (ihot = 2)


def test_console_restart_without_flux_out() -> None:
    (fatal,) = _feed(ConsoleParser(), _lines("restart_no_flux_out.stderr"))
    assert isinstance(fatal, Event)
    assert fatal.message == (
        "Fortran runtime error: Cannot open file './/outputs/flux.out': No such file or directory"
    )
    assert fatal.data == {"source": "schism_init.F90:1225"}
    messages = [
        e.message
        for e in _feed(ConsoleParser(), _lines("no_outputs_dir.stderr"))
        if isinstance(e, Event)
    ]
    # ranks interleave on stderr; each distinct error is reported once
    assert messages == [
        "Fortran runtime error: Cannot open file './/outputs/fatal.error': No such file or "
        "directory",
        "Fortran runtime error: Cannot open file './/outputs/mirror.out.scribe': No such file "
        "or directory",
    ]


# ------------------------------------------------------------------ combine_hotstart7

#: Stands in for combine_hotstart7: merges the per-rank files of one step.
COMBINE = """#!{python}
import pathlib, sys
step = sys.argv[sys.argv.index("-i") + 1]
parts = sorted(pathlib.Path(".").glob(f"hotstart_[0-9]*_{{step}}.nc"))
pathlib.Path(f"hotstart_it={{step}}.nc").write_bytes(b"".join(p.read_bytes() for p in parts))
print(" istep=", step)
"""


def test_iteration_argument() -> None:
    assert iteration(("combine_hotstart7", "-i", "576")) == 576
    assert iteration(("combine_hotstart7", "--iteration=1152")) == 1152
    assert iteration(("combine_hotstart7", "-i576")) == 576
    assert iteration(("combine_hotstart7",)) is None


def test_combine_contract_and_detection(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    _write_outputs(tmp_path, ["hotstart_000000_576.nc", "hotstart_000001_576.nc"])
    ctx = RunContext(cmd=("combine_hotstart7", "-i", "576"), cwd=outputs)
    assert select_adapter(ctx, load_adapters()).name == "schism-combine"
    assert SCHISM.detect(ctx) == 0.0
    assert_adapter_contract(SchismCombineAdapter(), ctx)


def _replay_run(cwd: Path, log: str, store: FileStore) -> RunRecord:
    exe = _replaying_exe(cwd, log)
    result = lifecycle.run(
        [str(exe), "4"], store=store, project="qa", adapters=load_adapters(), cwd=cwd
    )
    return _valid(result.record)  # type: ignore[arg-type]


def test_restart_chain_through_combine(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    first = _replay_run(_run_dir(tmp_path / "a"), "finished.mirror.out", store)
    outputs = tmp_path / "a" / "run" / "outputs"

    combine_exe = tmp_path / "combine_hotstart7"
    combine_exe.write_text(COMBINE.format(python=sys.executable))
    combine_exe.chmod(0o755)
    result = lifecycle.run(
        [str(combine_exe), "-i", "576"],
        store=store,
        project="qa",
        adapters=load_adapters(),
        cwd=outputs,
    )
    combine = _valid(result.record)  # type: ignore[arg-type]
    assert combine.model.adapter == "schism-combine" and combine.status is Status.FINISHED
    assert [(i.role, i.pattern, i.count) for i in combine.inputs or []] == [
        ("hotstart", "hotstart_[0-9]*_576.nc", 2),
        ("local_to_global", "local_to_global_[0-9]*", 0),  # not in this stand-in run
    ]
    (out,) = combine.outputs or []
    assert Path(out.path).name == "hotstart_it=576.nc"
    (link,) = combine.lineage or []
    assert (link.type, link.run_id) == ("restart_from", first.run_id)
    assert str(link.path).endswith("outputs/hotstart_[0-9]*_576.nc")

    restart_dir = _run_dir(tmp_path / "b")
    shutil.copy(outputs / "hotstart_it=576.nc", restart_dir / "hotstart.nc")  # copied, not linked
    param = restart_dir / "param.nml"
    param.write_text(param.read_text().replace("ihot = 0", "ihot = 2"))
    restart = _replay_run(restart_dir, "restart.mirror.out", store)
    assert restart.status is Status.FINISHED
    (link,) = restart.lineage or []
    assert (link.type, link.run_id) == ("restart_from", combine.run_id)


def test_wrapped_command_still_finds_executable(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    exe = cwd.parent / "bin" / EXE_NAME
    ctx = RunContext(
        cmd=("timeout", "600", "mpirun", "--bind-to", "none", "-np", "8", str(exe), "4"),
        cwd=cwd,
    )
    cfg = _cfg(ctx)
    assert cfg.facets.ntasks == 8
    build = SCHISM.build_info(cfg)
    assert build.executable is not None and build.executable.path.name == EXE_NAME
    assert build.source is not None and build.source.revision == "a47e799a"


def test_combined_hotstart_is_not_a_model_output(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path)
    _write_outputs(cwd, ["hotstart_000000_576.nc", "hotstart_it=576.nc"])
    report = SCHISM.post_run(_cfg(_ctx(cwd, mode="ingest")), RunOutcome(exit_code=None))
    assert [(r.role, r.pattern) for r in report.outputs] == [("hotstart", "hotstart_[0-9]*_576.nc")]
