# SPDX-License-Identifier: Apache-2.0
"""SWAN adapter, on real SWAN 41.51 runs (``tests/fixtures/swan``, see its README)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import Event, Metric, ParsedConfig, RunContext, RunOutcome
from sounding.adapters.swan import SwanAdapter
from sounding.adapters.swan.adapter import build_options, launch, read_swaninit
from sounding.adapters.swan.log import ConsoleParser, PrintParser
from sounding.adapters.testing import assert_adapter_contract
from sounding.core import lifecycle
from sounding.core.models import RunRecord, Status
from sounding.core.registry import load_adapters, select_adapter
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "swan"
INPUTS, RUNS = FIX / "inputs", FIX / "runs"
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text())
SWAN = SwanAdapter()


def _lines(case: str, name: str) -> list[str]:
    return (RUNS / case / name).read_text(encoding="utf-8").splitlines()


def _run_dir(tmp_path: Path, case: str, *, name: str | None = None, logs: bool = False) -> Path:
    """A run directory: the case's command file(s) and the synthetic inputs; its logs
    (as SWAN and swanrun left them) only with ``logs=True``."""
    cwd = tmp_path / (name or case)
    cwd.mkdir(parents=True)
    for path in INPUTS.iterdir():
        if path.suffix != ".py":
            shutil.copy(path, cwd / path.name)
    for path in (RUNS / case).iterdir():
        command = path.suffix == ".swn" or path.name in ("INPUT", "machinefile", "bay.loc")
        if command or logs:
            shutil.copy(path, cwd / path.name)
    return cwd


def _ctx(cwd: Path, *cmd: str, mode: str = "run") -> RunContext:
    return RunContext(cmd=tuple(cmd), cwd=cwd, mode=mode)  # type: ignore[arg-type]


def _cfg(ctx: RunContext) -> ParsedConfig:
    return SWAN.parse_config(ctx, SWAN.discover_config(ctx))


def _feed(parser: PrintParser | ConsoleParser, lines: list[str]) -> list[Metric | Event]:
    out: list[Metric | Event] = []
    for line in lines:
        out.extend(parser.feed(line))
    return out + parser.close()


def _events(records: list[Metric | Event]) -> list[Event]:
    return [r for r in records if isinstance(r, Event)]


def _metrics(records: list[Metric | Event]) -> list[Metric]:
    return [r for r in records if isinstance(r, Metric)]


def _valid(record: RunRecord) -> RunRecord:
    assert list(Draft202012Validator(SCHEMA).iter_errors(record.to_dict())) == []
    return record


# ------------------------------------------------------------------ detection


def test_detect_and_registry(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "stat")
    assert SWAN.detect(_ctx(cwd, "swanrun", "-input", "bay")) == 0.95
    assert SWAN.detect(_ctx(cwd, "swanrun", "-input", "missing")) == 0.9
    assert select_adapter(_ctx(cwd, "swanrun", "-input", "bay"), load_adapters()).name == "swan"
    mesh = _run_dir(tmp_path, "mesh")
    assert SWAN.detect(_ctx(mesh, "swan.exe")) == 0.95
    assert SWAN.detect(_ctx(mesh, "mpirun", "-np", "4", "/opt/swan/bin/swan.exe")) == 0.95
    assert SWAN.detect(_ctx(mesh, "mpirun", "-np", "4", "romsM", "ocean.in")) == 0.0
    # ingest without a command: a command file next to its PRINT
    done = _run_dir(tmp_path, "stat", name="done", logs=True)
    assert SWAN.detect(_ctx(done, mode="ingest")) == 0.8
    assert select_adapter(_ctx(done, mode="ingest"), load_adapters()).name == "swan"
    assert SWAN.detect(_ctx(tmp_path, mode="ingest")) == 0.0


def test_contract(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "coarse")
    assert_adapter_contract(
        SWAN,
        _ctx(cwd, "swanrun", "-input", "coarse"),
        sample_logs={
            "print": _lines("coarse", "coarse.prt"),
            "stdout": _lines("coarse", "stdout"),
            "stderr": _lines("fail-mpi", "stderr"),
        },
    )


# ------------------------------------------------------------------ pre-run


def test_launch() -> None:
    cwd = Path("/x")
    swanrun = launch(_ctx(cwd, "swanrun", "-input", "dir/bay.swn", "-mpi", "8"))
    assert (swanrun.swanrun, swanrun.name, swanrun.ntasks) == (True, "bay", 8)  # as swanrun
    omp = launch(_ctx(cwd, "swanrun", "-input", "bay", "-omp", "4"))
    assert (omp.ntasks, omp.threads) == (1, 4)
    assert launch(_ctx(cwd, "timeout", "600", "swan.exe")).ntasks is None


def test_config_files_and_parsed(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "stat", logs=True)
    cfg = _cfg(_ctx(cwd, "swanrun", "-input", "bay"))
    assert [(f.role, f.ref) for f in cfg.files] == [("main", "bay.swn"), ("swaninit", "swaninit")]
    main = cfg.parsed["main"]
    assert main["project"] == {"name": "bay", "nr": "S01"}
    assert main["mode"] == "stationary" and main["coordinates"] == "cartesian"
    assert main["grid"] == {"kind": "regular", "mxc": 80, "myc": 40, "mdc": 36, "msc": 30}
    # continuation lines joined, comments dropped
    assert "BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 8.0 0. 20." in main["commands"]
    assert "WIND 10. 0." in main["commands"]
    mesh = _cfg(_ctx(_run_dir(tmp_path, "mesh"), "swan.exe"))
    assert [(f.role, f.ref) for f in mesh.files] == [("main", "INPUT")]  # no swaninit yet


def test_swaninit(tmp_path: Path) -> None:
    init = read_swaninit(RUNS / "mpi")  # a parallel run's copy also lists rank weights
    assert (init.input, init.print, init.time_format) == ("INPUT", "PRINT", 1)
    renamed = tmp_path / "swaninit"
    text = (RUNS / "stat" / "swaninit").read_text()
    renamed.write_text(text.replace("INPUT  ", "bay.in ").replace("PRINT  ", "bay.out"))
    init = read_swaninit(tmp_path)
    assert (init.input, init.print) == ("bay.in", "bay.out")
    cwd = tmp_path / "run"
    cwd.mkdir()
    shutil.copy(renamed, cwd / "swaninit")
    (cwd / "bay.in").write_text((RUNS / "mesh" / "INPUT").read_text())
    cfg = _cfg(_ctx(cwd, "swan.exe"))
    assert cfg.files[0].ref == "bay.in"
    (print_source,) = [s for s in SWAN.log_sources(cfg) if s.role == "print"]
    assert str(print_source.path) == "bay.out"


def test_facets(tmp_path: Path) -> None:
    stat = _cfg(_ctx(_run_dir(tmp_path, "stat"), "swanrun", "-input", "bay")).facets
    assert stat.sim_start is None and stat.ntasks == 1
    (grid,) = stat.grids or []
    assert (grid.type, grid.n_horizontal, grid.n_vertical, grid.dt_s) == (
        "structured",
        81 * 41,  # mxc meshes: mxc + 1 points
        1,
        None,  # stationary
    )
    coarse = _cfg(_ctx(_run_dir(tmp_path, "coarse"), "swanrun", "-input", "coarse")).facets
    assert (coarse.sim_start, coarse.sim_end) == ("2024-01-01T00:00:00", "2024-01-02T00:00:00")
    assert coarse.grids and coarse.grids[0].dt_s == 600.0
    mesh = _cfg(_ctx(_run_dir(tmp_path, "mesh"), "swan.exe")).facets
    (grid,) = mesh.grids or []
    assert grid.type == "unstructured" and grid.n_horizontal == 231
    assert grid.dims == {"mdc": 36, "msc": 30, "nodes": 231, "elements": 400}
    mpi = _cfg(_ctx(_run_dir(tmp_path, "mpi"), "mpirun", "-np", "4", "swan.exe")).facets
    assert mpi.ntasks == 4
    swanrun = _cfg(
        _ctx(_run_dir(tmp_path, "mpi-swanrun"), "swanrun", "-input", "coarse", "-mpi", "4")
    )
    assert swanrun.facets.ntasks == 4


def test_bbox_for_spherical_grids(tmp_path: Path) -> None:
    cwd = tmp_path / "geo"
    cwd.mkdir()
    (cwd / "INPUT").write_text(
        "COORDINATES SPHERICAL\n"
        "CGRID -76. 34. 0. 2. 1.5 40 30 CIRCLE 36 0.05 1.0 30\nCOMPUTE\nSTOP\n"
    )
    bbox = _cfg(_ctx(cwd, "swan.exe")).facets.bbox
    assert bbox is not None
    assert (bbox.west, bbox.south, bbox.east, bbox.north) == (-76.0, 34.0, -74.0, 35.5)
    cartesian = _cfg(_ctx(_run_dir(tmp_path, "stat"), "swanrun", "-input", "bay")).facets
    assert cartesian.bbox is None


def test_inputs(tmp_path: Path) -> None:
    stat = _cfg(_ctx(_run_dir(tmp_path, "stat"), "swanrun", "-input", "bay"))
    assert [(r.role, r.ref, r.exists) for r in SWAN.discover_inputs(stat)] == [
        ("bottom", "bay.bot", True),
        ("locations", "bay.loc", True),
    ]
    mesh = _cfg(_ctx(_run_dir(tmp_path, "mesh"), "swan.exe"))
    assert [(r.role, r.ref) for r in SWAN.discover_inputs(mesh)] == [
        ("grid", "baymesh.node"),
        ("grid", "baymesh.ele"),
        ("bottom", "bay.bot"),
        ("locations", "bay.loc"),
    ]
    nest = _cfg(_ctx(_run_dir(tmp_path, "nest"), "swanrun", "-input", "fine"))
    assert [(r.role, r.ref, r.exists) for r in SWAN.discover_inputs(nest)] == [
        ("bottom", "../coarse/bay.bot", False),  # relative to the run directory, as SWAN
        ("nest", "../coarse/nest.bnd", False),
    ]


def test_series_file_lists_inputs(tmp_path: Path) -> None:
    cwd = tmp_path / "series"
    cwd.mkdir()
    (cwd / "winds.txt").write_text("wind_00.dat\nwind_06.dat\n")
    (cwd / "INPUT").write_text(
        "CGRID 0 0 0 10 10 10 10 CIRCLE 36 0.05 1.0 30\n"
        "INPGRID WIND 0 0 0 1 1 10 10 NONSTAT 20240101.00 6 HR 20240101.06\n"
        "READINP WIND 1. SERIES 'winds.txt' 1 0 FREE\nCOMPUTE\nSTOP\n"
    )
    refs = SWAN.discover_inputs(_cfg(_ctx(cwd, "swan.exe")))
    assert [(r.role, r.ref) for r in refs] == [
        ("wind", "winds.txt"),
        ("wind", "wind_00.dat"),
        ("wind", "wind_06.dat"),
    ]


def test_restart_and_nest_hints(tmp_path: Path) -> None:
    coarse = tmp_path / "coarse"
    coarse.mkdir()
    (coarse / "nest.bnd").write_text("SWAN   1\n")
    (coarse / "coarse.hot").write_text("SWAN   1\n")
    nest = _cfg(_ctx(_run_dir(tmp_path, "nest"), "swanrun", "-input", "fine"))
    assert [(h.type, h.role, h.path.name) for h in SWAN.lineage_hints(nest)] == [
        ("nested_in", "nest", "nest.bnd")
    ]
    restart = _cfg(_ctx(_run_dir(tmp_path, "restart"), "swanrun", "-input", "coarse"))
    assert [(h.type, h.path.name) for h in SWAN.lineage_hints(restart)] == [
        ("restart_from", "coarse.hot")  # nonstationary: continues the hotfile's clock
    ]
    mpi = tmp_path / "mpi"
    mpi.mkdir()
    for rank in range(1, 5):
        (mpi / f"coarse.hot-{rank:03d}").write_text("x")
    parallel = _cfg(_ctx(_run_dir(tmp_path, "mpi-restart"), "mpirun", "-np", "4", "swan.exe"))
    (hint,) = SWAN.lineage_hints(parallel)
    assert (hint.type, hint.path, hint.pattern) == (
        "restart_from",
        mpi,
        "coarse.hot-[0-9][0-9][0-9]",
    )
    stationary = tmp_path / "stationary"
    stationary.mkdir()
    (stationary / "INPUT").write_text(
        "CGRID 0 0 0 20000 10000 80 40 CIRCLE 36 0.05 1.0 30\n"
        "INITIAL HOTSTART '../coarse/coarse.hot'\nCOMPUTE\nSTOP\n"
    )
    (hint,) = SWAN.lineage_hints(_cfg(_ctx(stationary, "swan.exe")))
    assert hint.type == "initialized_from"  # a first guess only


def test_build_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd = _run_dir(tmp_path, "stat")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "swan.exe"
    exe.write_bytes(b"\x7fELF\x00mpi_init_\x00nf90_open\x00")  # linked-symbol names only
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    build = SWAN.build_info(_cfg(_ctx(cwd, "swanrun", "-input", "bay")))
    assert build.executable is not None and build.executable.path.name == "swan.exe"
    assert build.build_options == ["MPI", "NETCDF"]
    assert build.extra == {"launcher": "swanrun"}
    assert build_options(tmp_path / "missing") is None
    assert SWAN.build_info(_cfg(_ctx(cwd, mode="ingest"))).executable is None  # no guessing


def test_log_sources(tmp_path: Path) -> None:
    def prints(ctx: RunContext) -> tuple[str, str | None]:
        (source,) = [s for s in SWAN.log_sources(_cfg(ctx)) if s.role == "print"]
        final = source.final_path
        return str(source.path), (str(final) if final else None)

    stat = _run_dir(tmp_path, "stat")
    assert prints(_ctx(stat, "swanrun", "-input", "bay")) == ("PRINT", "bay.prt")
    assert prints(_ctx(stat, "swanrun", "-input", "bay", "-mpi", "4")) == (
        "PRINT-001",
        "bay.prt-001",
    )
    mpi = _run_dir(tmp_path, "mpi")
    assert prints(_ctx(mpi, "mpirun", "-np", "4", "swan.exe")) == ("PRINT-001", None)
    assert prints(_ctx(_run_dir(tmp_path, "mesh"), "swan.exe")) == ("PRINT", None)
    # ingest: whatever was left behind; the rank count from the per-rank files
    done = _run_dir(tmp_path, "mpi-swanrun", name="done", logs=True)
    assert prints(_ctx(done, mode="ingest")) == ("coarse.prt-001", None)
    assert _cfg(_ctx(done, mode="ingest")).facets.ntasks == 4


# ------------------------------------------------------------------ parsers


def test_print_stationary() -> None:
    records = _feed(PrintParser(), _lines("stat", "bay.prt"))
    metrics = _metrics(records)
    assert [(m.name, m.iteration) for m in metrics][:2] == [
        ("accuracy_pct", 2),  # iteration 1 is "not possible to compute"
        ("accuracy_pct", 3),
    ]
    assert metrics[-1].value == 100.0  # converged: 100.00 % (99.50 % required)
    assert all(m.step is None for m in metrics)
    assert [e.type for e in _events(records)] == ["swan.header", "finished"]
    assert _events(records)[0].data == {"version": "41.51AB"}


def test_print_stationary_unstructured() -> None:
    metrics = _metrics(_feed(PrintParser(), _lines("mesh", "PRINT")))
    assert [m.iteration for m in metrics] == list(range(2, 19))  # "iteration N", no sweep
    assert metrics[-1].value == 100.0


def test_print_nonstationary() -> None:
    start = datetime(2024, 1, 1)  # noqa: DTZ001 (SWAN times carry no zone)
    metrics = _metrics(_feed(PrintParser(start=start), _lines("coarse", "coarse.prt")))
    assert len(metrics) == 144  # 24 h in 10-minute steps
    first, last = metrics[0], metrics[-1]
    assert (first.name, first.step, first.model_time_s) == ("model_time_s", 1, 600.0)
    assert (last.step, last.model_time_s, last.value) == (144, 86400.0, 86400.0)
    restart = _metrics(
        _feed(PrintParser(start=start.replace(day=2)), _lines("restart", "coarse.prt"))
    )
    assert (restart[0].model_time_s, restart[-1].model_time_s) == (600.0, 21600.0)


def test_print_error_stops_the_computation() -> None:
    events = _events(_feed(PrintParser(), _lines("fail-cfl", "coarse.prt")))
    assert [e.type for e in events] == ["swan.header", "error", "fatal"]
    fatal = events[-1]
    assert fatal.message is not None and fatal.message.startswith(
        "It is inadvisable to use the higher order scheme"
    )
    assert fatal.data == {"level": "Error", "step": 2} and fatal.step == 2


def test_print_error_below_maxerr_is_not_fatal() -> None:
    events = _events(_feed(PrintParser(), _lines("maxerr", "coarse.prt")))
    assert [e.type for e in events] == ["swan.header", "error", "finished"]  # SET maxerr=2


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("fail-locations", "Error reading point coord. from file"),
        ("fail-unknown-command", "Illegal keyword: XYZZY"),
        ("fail-bottom-short", "Unexpected end of file while reading UNKNOWN_FILE"),
        ("fail-hotstart-grid", "grid on hotstart file differs from one in CGRID command"),
        ("fail-missing-bottom", "File cannot be opened/does not exist: nothere.bot"),
    ],
)
def test_print_failed_runs(case: str, message: str) -> None:
    print_file = next(p.name for p in (RUNS / case).iterdir() if p.suffix == ".prt")
    events = _events(_feed(PrintParser(), _lines(case, print_file)))
    fatal = [e for e in events if e.type == "fatal"]
    assert [e.message for e in fatal] == [message]
    # "No start of computation": SWAN still echoes STOP and writes norm_end; not a normal end
    assert "finished" not in [e.type for e in events]


def test_print_warnings_once_each() -> None:
    events = _events(_feed(PrintParser(), _lines("nest-shifted", "fine.prt")))
    warnings = [e for e in events if e.type == "warning"]
    assert [w.message for w in warnings] == ["Differences in wave height at the boundary"]
    assert events[-1].type == "finished"  # a shifted nest is only a warning for SWAN


def test_console() -> None:
    assert _events(_feed(ConsoleParser(), _lines("coarse", "stdout"))) == []
    (fatal,) = _events(_feed(ConsoleParser(), _lines("fail-no-swn", "stdout")))
    assert (fatal.type, fatal.message) == ("fatal", "file nothere.swn does not exist")
    (abort,) = _events(_feed(ConsoleParser(), _lines("fail-mpi", "stderr")))
    assert (abort.type, abort.message) == ("error", "MPI_ABORT on rank 1")
    assert abort.data == {"rank": 1, "source": "MPI_ABORT", "errorcode": 4}
    runtime = _feed(
        ConsoleParser(),
        ["At line 12 of file swanpre1.f (unit = 3)", "Fortran runtime error: End of file"],
    )
    assert _events(runtime)[0].data == {"source": "swanpre1.f:12"}


# ------------------------------------------------------------------ post-run


def _touch(cwd: Path, *names: str) -> None:
    for name in names:
        (cwd / name).write_bytes(b"x")


def test_post_run_outputs(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "stat")
    _touch(cwd, "bay.mat")  # left over from an earlier run: not this run's output
    cfg = _cfg(_ctx(cwd, "swanrun", "-input", "bay"))
    _touch(cwd, "bay.tab", "bay.spc", "bay.vts")  # SWAN writes bay.vtk as .vts
    report = SWAN.post_run(cfg, RunOutcome(exit_code=0))
    assert [(o.role, o.path.name) for o in report.outputs] == [
        ("table", "bay.tab"),
        ("spectra", "bay.spc"),
        ("block", "bay.vts"),
    ]
    mpi = _run_dir(tmp_path, "mpi")
    cfg = _cfg(_ctx(mpi, "mpirun", "-np", "4", "swan.exe"))
    _touch(
        mpi, "nest.bnd", "coarse.tab", "coarse.mat", *[f"coarse.hot-{r:03d}" for r in (1, 2, 3, 4)]
    )
    outputs = SWAN.post_run(cfg, RunOutcome(exit_code=0)).outputs
    assert [(o.role, o.kind or "file", o.pattern or o.path.name) for o in outputs] == [
        ("nest", "file", "nest.bnd"),
        ("table", "file", "coarse.tab"),  # collected by rank 0: one file
        ("block", "file", "coarse.mat"),
        ("hotstart", "fileset", "coarse.hot-[0-9][0-9][0-9]"),  # one per rank
    ]


def test_post_run_errfile_and_version(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "fail-missing-bottom")
    cfg = _cfg(_ctx(cwd, "swanrun", "-input", "bay"))
    shutil.copy(RUNS / "fail-missing-bottom" / "bay.erf", cwd / "bay.erf")
    header = Event(type="swan.header", data={"version": "41.51AB"})
    report = SWAN.post_run(cfg, RunOutcome(exit_code=0, events=(header,)))
    (fatal,) = report.events
    assert fatal.message == "File cannot be opened/does not exist: nothere.bot"
    assert fatal.data == {"source": "bay.erf", "level": "Terminating error"}
    assert report.build is not None and report.build.source is not None
    assert report.build.source.version == "41.51AB"
    # already reported by PRINT: not twice
    again = Event(type="fatal", message="File cannot be opened/does not exist: nothere.bot")
    assert SWAN.post_run(cfg, RunOutcome(exit_code=0, events=(again,))).events == []


def test_post_run_ignores_stale_errfile(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "stat")
    shutil.copy(RUNS / "fail-missing-bottom" / "bay.erf", cwd / "bay.erf")
    cfg = _cfg(_ctx(cwd, "swanrun", "-input", "bay"))  # before the run: a leftover
    assert SWAN.post_run(cfg, RunOutcome(exit_code=0)).events == []


# ------------------------------------------------------------------ whole runs

STAND_IN = """#!{python}
# Stand-in for swanrun / swan.exe: replays a real PRINT as SWAN writes it, then does
# what swanrun does afterwards (rename PRINT to <name>.prt).
import os, pathlib, sys, time
spec = {spec!r}
src = pathlib.Path(spec["print"])
with open(spec["live"], "w") as fh:
    for line in src.read_text().splitlines(keepends=True):
        fh.write(line)
        fh.flush()
for name in spec["outputs"]:
    pathlib.Path(name).write_text(name)
if spec["norm_end"]:
    pathlib.Path("norm_end").write_text("  Normal end of run\\n")
if spec["errfile"]:
    pathlib.Path(spec["errfile"][0]).write_text(pathlib.Path(spec["errfile"][1]).read_text())
time.sleep(0.2)
if spec["final"]:
    os.replace(spec["live"], spec["final"])
sys.stdout.write(spec["stdout"])
sys.exit(spec["code"])
"""


def _stand_in(
    tmp_path: Path,
    name: str,
    *,
    case: str,
    print_file: str,
    live: str = "PRINT",
    final: str | None = None,
    outputs: tuple[str, ...] = (),
    norm_end: bool = True,
    errfile: tuple[str, str] | None = None,
    code: int = 0,
) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    exe = bin_dir / name
    spec = {
        "print": str(RUNS / case / print_file),
        "live": live,
        "final": final,
        "outputs": list(outputs),
        "norm_end": norm_end,
        "errfile": [errfile[0], str(RUNS / case / errfile[1])] if errfile else None,
        "stdout": "\n SWAN is preparing computation\n\n",
        "code": code,
    }
    exe.write_text(STAND_IN.format(python=sys.executable, spec=spec))
    exe.chmod(0o755)
    return exe


def _run(cmd: list[str], cwd: Path, store: FileStore) -> RunRecord:
    result = lifecycle.run(cmd, store=store, project="qa", adapters=load_adapters(), cwd=cwd)
    assert result.record is not None
    return _valid(result.record)


def test_run_swanrun_finished(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "coarse")
    exe = _stand_in(
        tmp_path,
        "swanrun",
        case="coarse",
        print_file="coarse.prt",
        final="coarse.prt",
        outputs=("coarse.tab", "nest.bnd", "coarse.hot"),
    )
    store = FileStore(tmp_path / "store")
    record = _run([str(exe), "-input", "coarse"], cwd, store)
    assert record.status is Status.FINISHED and record.model.adapter == "swan"
    assert record.build is not None and record.build.source is not None
    assert record.build.source.version == "41.51AB"
    assert record.facets.sim_end == "2024-01-02T00:00:00"
    assert [(o.role, o.path.name) for o in record.outputs or []] == [
        ("nest", "nest.bnd"),
        ("table", "coarse.tab"),
        ("hotstart", "coarse.hot"),
    ]
    (log,) = [entry for entry in record.logs or [] if entry.role == "print"]
    assert log.source_path is not None and log.source_path.name == "coarse.prt"  # after rename
    run_dir = store.run_dir("qa", record.run_id)
    metrics = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(metrics) == 144 and json.loads(metrics[-1])["step"] == 144


def test_run_error_with_exit_zero_is_failed(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "fail-cfl")
    exe = _stand_in(
        tmp_path,
        "swanrun",
        case="fail-cfl",
        print_file="coarse.prt",
        final="coarse.prt",
        norm_end=False,
        errfile=("coarse.erf", "coarse.erf"),
    )
    result = lifecycle.run(
        [str(exe), "-input", "coarse"],
        store=FileStore(tmp_path / "store"),
        project="qa",
        adapters=load_adapters(),
        cwd=cwd,
    )
    assert result.exit_code == 0  # SWAN's exit status, unchanged
    record = _valid(result.record)  # type: ignore[arg-type]
    assert record.status is Status.FAILED
    assert record.status_detail is not None and record.status_detail.step == 2
    assert (record.status_detail.message or "").startswith("It is inadvisable")


def _ingest(tmp_path: Path, case: str) -> RunRecord:
    cwd = _run_dir(tmp_path, case, logs=True)
    return _valid(
        lifecycle.ingest(
            cwd, store=FileStore(tmp_path / "store"), project="qa", adapters=load_adapters()
        )
    )


@pytest.mark.parametrize(
    ("case", "status", "message"),
    [
        ("stat", Status.FINISHED, None),
        ("mesh", Status.FINISHED, None),
        ("coarse", Status.FINISHED, None),
        ("mpi", Status.FINISHED, None),
        ("mpi-swanrun", Status.FINISHED, None),
        ("maxerr", Status.FINISHED, None),
        ("fail-cfl", Status.FAILED, "It is inadvisable to use the higher order scheme"),
        ("fail-locations", Status.FAILED, "Error reading point coord. from file"),
        ("fail-missing-bottom", Status.FAILED, "File cannot be opened/does not exist"),
        ("fail-mpi", Status.FAILED, "exit code unknown"),  # MPI_ABORT: PRINT never written
    ],
)
def test_ingest(tmp_path: Path, case: str, status: Status, message: str | None) -> None:
    record = _ingest(tmp_path, case)
    assert record.model.adapter == "swan"
    assert record.status is status
    if message is not None:
        assert record.status_detail is not None
        assert (record.status_detail.message or "").startswith(message)


def test_ingest_mpi_rank_count(tmp_path: Path) -> None:
    cwd = _run_dir(tmp_path, "mpi", logs=True)
    for rank in range(1, 5):  # the hotfiles are not kept in the fixture
        (cwd / f"coarse.hot-{rank:03d}").write_text("x")
    store = FileStore(tmp_path / "store")
    record = _valid(lifecycle.ingest(cwd, store=store, project="qa", adapters=load_adapters()))
    assert record.facets.ntasks == 4
    (hot,) = [o for o in record.outputs or [] if o.role == "hotstart"]
    assert (hot.kind, hot.pattern) == ("fileset", "coarse.hot-[0-9][0-9][0-9]")
    logs = {log.role: log.source_path for log in record.logs or []}
    assert logs["print"] is not None and logs["print"].name == "PRINT-001"


def test_lineage_nest_and_restart(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    coarse = _run_dir(tmp_path, "coarse")
    swanrun = _stand_in(
        tmp_path,
        "swanrun",
        case="coarse",
        print_file="coarse.prt",
        final="coarse.prt",
        outputs=("nest.bnd", "coarse.hot", "coarse.tab"),
    )
    first = _run([str(swanrun), "-input", "coarse"], coarse, store)
    nest = _run_dir(tmp_path, "nest")
    shutil.rmtree(tmp_path / "bin")
    swanrun = _stand_in(tmp_path, "swanrun", case="nest", print_file="fine.prt", final="fine.prt")
    nested = _run([str(swanrun), "-input", "fine"], nest, store)
    assert [(link.type, link.run_id) for link in nested.lineage or []] == [
        ("nested_in", first.run_id)
    ]
    restart = _run_dir(tmp_path, "restart")
    shutil.rmtree(tmp_path / "bin")
    swanrun = _stand_in(
        tmp_path, "swanrun", case="restart", print_file="coarse.prt", final="coarse.prt"
    )
    again = _run([str(swanrun), "-input", "coarse"], restart, store)
    assert [(link.type, link.run_id) for link in again.lineage or []] == [
        ("restart_from", first.run_id)
    ]


def test_lineage_mpi_hotfiles(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mpirun = bin_dir / "mpirun"
    mpirun.write_text(f"#!{sys.executable}\nimport os, sys\nos.execv(sys.argv[3], sys.argv[3:])\n")
    mpirun.chmod(0o755)
    hotfiles = tuple(f"coarse.hot-{r:03d}" for r in range(1, 5))
    mpi = _run_dir(tmp_path, "mpi")
    swan = _stand_in(
        tmp_path, "swan.exe", case="mpi", print_file="PRINT-001", live="PRINT-001", outputs=hotfiles
    )
    first = _run([str(mpirun), "-np", "4", str(swan)], mpi, store)
    assert first.facets.ntasks == 4
    (hot,) = [o for o in first.outputs or [] if o.role == "hotstart"]
    assert (hot.kind, hot.pattern, hot.count) == ("fileset", "coarse.hot-[0-9][0-9][0-9]", 4)
    restart = _run_dir(tmp_path, "mpi-restart")
    swan.unlink()
    swan = _stand_in(
        tmp_path, "swan.exe", case="mpi-restart", print_file="PRINT-001", live="PRINT-001"
    )
    again = _run([str(mpirun), "-np", "4", str(swan)], restart, store)
    assert [(link.type, link.run_id) for link in again.lineage or []] == [
        ("restart_from", first.run_id)
    ]
