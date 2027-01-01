# SPDX-License-Identifier: Apache-2.0
"""SWAN adapter.

A SWAN run reads one command file: ``INPUT`` in the run directory, or ``<name>.swn``
that ``swanrun -input <name>`` copies to ``INPUT`` (and deletes afterwards). SWAN
reports to ``PRINT`` (``PRINT-001`` ... per MPI rank) and writes errors to ``Errfile``
as well; ``swanrun`` renames both to ``<name>.prt`` / ``<name>.erf`` when SWAN exits.
A ``swaninit`` file, created by the first run in a directory, may rename ``INPUT`` and
``PRINT``. ``norm_end`` is written when SWAN reaches ``STOP``. SWAN exits with status 0
after an error, so errors come from ``PRINT`` and ``Errfile``.
"""

from __future__ import annotations

import dataclasses
import glob
import math
import os
import re
import shutil
from datetime import datetime
from pathlib import Path, PurePosixPath

from sounding import __version__
from sounding.adapters.base import (
    BuildInfo,
    ConfigFile,
    Event,
    Facets,
    FileRef,
    LineageHint,
    LogSource,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.adapters.swan import model
from sounding.adapters.swan.commands import CommandFile, parse
from sounding.adapters.swan.log import ConsoleParser, PrintParser
from sounding.core.command import find_executable, launcher_ntasks
from sounding.core.models import BBox, Executable, GridFacet, LineageType, SourceInfo

EXECUTABLE_RE = re.compile(r"^swan([_.-].*)?(\.exe)?$", re.IGNORECASE)
SWANRUN = "swanrun"

MAX_COMMAND_BYTES = 4 * 1024 * 1024
MAX_EXE_SCAN_BYTES = 256 * 1024 * 1024
MAX_BBOX_NODES = 5_000_000
_SNIFF_BYTES = 64 * 1024

#: swanrun's MPI rank suffix on PRINT / Errfile / hotfiles (``-001``).
RANK_SUFFIX = "-[0-9][0-9][0-9]"
NORM_END = "norm_end"
SWANINIT = "swaninit"

#: Symbols that reveal the optional parts SWAN was built with (CMake options).
_BUILD_SYMBOLS: tuple[tuple[str, bytes], ...] = (
    ("MPI", rb"\bmpi_init_?\b|\bMPI_Init\b"),
    ("OPENMP", rb"\bomp_get_num_threads_?\b|\bGOMP_parallel\b"),
    ("NETCDF", rb"\bnf90_open\b|__netcdf_MOD_nf90_open|\bnf_open_?\b"),
    ("METIS", rb"\bMETIS_PartGraph\w*\b"),
)


def _posix(path: Path) -> PurePosixPath:
    return PurePosixPath(path.as_posix())


def _join(cwd: Path, name: str) -> Path:
    """``cwd / name`` with ``..`` folded (``run/../coarse/nest.bnd`` -> ``coarse/nest.bnd``);
    symbolic links are kept."""
    return Path(os.path.normpath(cwd / name))


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _int(token: str) -> int | None:
    try:
        return int(token)
    except ValueError:
        return None


# ---------------------------------------------------------------------- run setup


@dataclasses.dataclass(frozen=True)
class Launch:
    """How SWAN was started."""

    swanrun: bool
    name: str | None
    """``swanrun -input <name>``: the project name (``.swn`` dropped, as swanrun does)."""
    ntasks: int | None
    threads: int | None


def launch(ctx: RunContext) -> Launch:
    cmd = ctx.cmd
    at = next((i for i, t in enumerate(cmd) if Path(t).name == SWANRUN), None)
    if at is None:
        return Launch(swanrun=False, name=None, ntasks=launcher_ntasks(cmd, ctx.cwd), threads=None)
    opts: dict[str, str] = {}
    args = cmd[at + 1 :]
    for flag, value in zip(args[::2], args[1::2], strict=False):
        opts[flag] = value
    name = opts.get("-input")
    if name is not None:
        name = Path(name).name.removesuffix(".swn")  # swanrun: `basename $2 .swn`
    mpi = _int(opts.get("-mpi", ""))
    omp = _int(opts.get("-omp", ""))
    return Launch(swanrun=True, name=name, ntasks=mpi or 1, threads=omp)


@dataclasses.dataclass(frozen=True)
class InitFile:
    """The names ``swaninit`` gives the command and print files, and the time format."""

    input: str = "INPUT"
    print: str = "PRINT"
    time_format: int = 1


def read_swaninit(cwd: Path) -> InitFile:
    """``swaninit`` (``ocpids.ftn``): version, institute, then unit/name pairs for the
    command file and the print file, ..., and the time format code."""
    try:
        lines = (cwd / SWANINIT).read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return InitFile()
    if len(lines) < 6:
        return InitFile()
    version = _int(lines[0].split()[0]) if lines[0].split() else None
    input_name = lines[3][:40].strip() or "INPUT"
    print_name = lines[5][:40].strip() or "PRINT"
    # after: prtest unit, test file, screen, iunmax, comid, tabc, dirch1, dirch2 (v >= 2)
    fmt_at = 14 if (version or 0) >= 2 else 12
    if version is not None and version < 3:
        return InitFile(input_name, print_name)
    fmt = _int(lines[fmt_at].split()[0]) if len(lines) > fmt_at and lines[fmt_at].split() else None
    return InitFile(input_name, print_name, fmt or 1)


def _swan_exe(cwd: Path, ctx_cmd: tuple[str, ...]) -> Path | None:
    """The SWAN binary: on the command line, or the ``swan.exe`` swanrun runs (the one
    in the run directory first, as swanrun puts ``.`` first on ``PATH``). None when the
    command is unknown."""
    if not ctx_cmd:
        return None
    exe = find_executable(ctx_cmd, cwd)
    if exe is not None and exe.name != SWANRUN:
        return exe
    if not any(Path(t).name == SWANRUN for t in ctx_cmd):
        return None
    local = cwd / "swan.exe"
    if local.is_file() and os.access(local, os.X_OK):
        return local.resolve()
    found = shutil.which("swan.exe")
    return Path(found).resolve() if found else None


def build_options(exe: Path) -> list[str] | None:
    """Optional parts (MPI, OpenMP, netCDF, METIS) from the binary's linked symbols."""
    try:
        if exe.stat().st_size > MAX_EXE_SCAN_BYTES:
            return None
        data = exe.read_bytes()
    except OSError:
        return None
    return [name for name, pattern in _BUILD_SYMBOLS if re.search(pattern, data)]


# ------------------------------------------------------------------------ adapter


class SwanAdapter:
    name = "swan"
    version = __version__

    # -- detection and config files -------------------------------------------

    @staticmethod
    def _uses_swan(cmd: tuple[str, ...]) -> bool:
        return any(Path(t).name == SWANRUN or EXECUTABLE_RE.match(Path(t).name) for t in cmd)

    @staticmethod
    def _looks_like_commands(path: Path) -> bool:
        try:
            with path.open("rb") as fh:
                head = fh.read(_SNIFF_BYTES).upper()
        except OSError:
            return False
        return bool(re.search(rb"^\s*(CGRID|PROJ)", head, re.MULTILINE))

    def _command_file(self, ctx: RunContext) -> Path | None:
        run = launch(ctx)
        if run.swanrun:
            return ctx.cwd / f"{run.name}.swn" if run.name else None
        init = read_swaninit(ctx.cwd)
        path = ctx.cwd / init.input
        if ctx.cmd or path.is_file():
            return path
        # ingest, after swanrun deleted INPUT: the .swn whose .prt is newest
        candidates = sorted(ctx.cwd.glob("*.swn"))
        with_print = [p for p in candidates if p.with_suffix(".prt").is_file()]
        if with_print:
            return max(with_print, key=lambda p: _mtime_ns(p.with_suffix(".prt")) or 0)
        return candidates[0] if len(candidates) == 1 else None

    def detect(self, ctx: RunContext) -> float:
        if ctx.cmd and self._uses_swan(ctx.cmd):
            path = self._command_file(ctx)
            return 0.95 if path is not None and path.is_file() else 0.9
        if not ctx.cmd:  # ingest without a command: the run directory decides
            path = self._command_file(ctx)
            return 0.8 if path is not None and self._looks_like_commands(path) else 0.0
        return 0.0

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        files: list[ConfigFile] = []
        path = self._command_file(ctx)
        if path is not None:
            files.append(
                ConfigFile(role="main", path=_posix(path), ref=path.name, exists=path.is_file())
            )
        init = ctx.cwd / SWANINIT
        if init.is_file():
            files.append(ConfigFile(role="swaninit", path=_posix(init), ref=SWANINIT))
        return files

    # -- parsing --------------------------------------------------------------

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        cfg = ParsedConfig(context=ctx, files=files)
        run = launch(ctx)
        init = read_swaninit(ctx.cwd)
        cfg.state.update(launch=run, init=init)
        main = next((f for f in files if f.role == "main" and f.exists and f.path), None)
        cf = CommandFile()
        if main is not None and main.path is not None:
            path = Path(main.path)
            if path.stat().st_size <= MAX_COMMAND_BYTES:
                cf = parse(path.read_text(encoding="utf-8", errors="replace"))
        cfg.state["commands"] = cf
        if cf.commands:
            cfg.parsed["main"] = model.summary(cf)
        cfg.facets = self._facets(ctx, cf, run, init)
        if ctx.mode == "ingest":
            swn = main is not None and main.path is not None and main.path.suffix == ".swn"
            stem = main.path.stem if swn and main is not None and main.path else None
            found, ntasks = _saved_print(ctx.cwd, init.print, stem)
            cfg.state["saved_print"] = found
            if ntasks is not None and cfg.facets.ntasks is None:
                cfg.facets.ntasks = ntasks
        if ctx.mode == "run":  # ingest: every existing output counts
            cfg.state["before"] = {
                p.name: _mtime_ns(p) for p in self._watched(ctx.cwd) if p.is_file()
            }
        return cfg

    @staticmethod
    def _watched(cwd: Path) -> list[Path]:
        try:
            return sorted(cwd.iterdir())
        except OSError:
            return []

    def _facets(self, ctx: RunContext, cf: CommandFile, run: Launch, init: InitFile) -> Facets:
        facets = Facets(ntasks=run.ntasks)
        if run.ntasks is None and ctx.cmd:
            facets.ntasks = 1  # swan.exe without a launcher: one process
        comps = model.computes(cf) if init.time_format == 1 else []
        starts = [c.start for c in comps if c.start is not None]
        ends = [c.end for c in comps if c.end is not None]
        if starts:
            facets.sim_start = starts[0].isoformat()
        if ends:
            facets.sim_end = ends[-1].isoformat()
        g = model.grid(cf)
        if g is not None:
            dt = next((c.dt_s for c in comps if not c.stationary and c.dt_s), None)
            facets.grids = [self._grid_facet(ctx.cwd, g, dt)]
            facets.bbox = self._bbox(ctx.cwd, g) if model.spherical(cf) else None
        return facets

    @staticmethod
    def _grid_facet(cwd: Path, g: model.Grid, dt: float | None) -> GridFacet:
        dims = dict(g.dims)
        n_horizontal: int | None = None
        if g.kind == "unstructured":
            nodes, elements = _unstructured_size(cwd, g)
            if nodes:
                dims.update(nodes=nodes)
                n_horizontal = nodes
            if elements:
                dims.update(elements=elements)
        elif "mxc" in dims and "myc" in dims:
            n_horizontal = (dims["mxc"] + 1) * (dims["myc"] + 1)  # mxc meshes: mxc+1 points
        return GridFacet(
            type="unstructured" if g.kind == "unstructured" else "structured",
            dims=dims or None,
            n_horizontal=n_horizontal,
            n_vertical=1,
            dt_s=dt,
        )

    @staticmethod
    def _bbox(cwd: Path, g: model.Grid) -> BBox | None:
        if g.kind == "regular" and g.origin and g.size:
            x0, y0 = g.origin
            xl, yl = g.size
            a = math.radians(g.angle or 0.0)
            corners = [
                (x0 + u * math.cos(a) - v * math.sin(a), y0 + u * math.sin(a) + v * math.cos(a))
                for u, v in ((0, 0), (xl, 0), (0, yl), (xl, yl))
            ]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            box: BBox | None = BBox(west=min(xs), south=min(ys), east=max(xs), north=max(ys))
        elif (
            g.kind == "unstructured" and g.unstructured_format == "triangle" and g.unstructured_base
        ):
            box = _triangle_bbox(cwd / f"{g.unstructured_base}.node")
        else:
            return None
        if box is None or not (
            -180 <= box.west <= box.east <= 360 and -90 <= box.south <= box.north <= 90
        ):
            return None
        return box

    # -- inputs ---------------------------------------------------------------

    @staticmethod
    def _commands(cfg: ParsedConfig) -> CommandFile:
        cf = cfg.state.get("commands")
        return cf if isinstance(cf, CommandFile) else CommandFile()

    @staticmethod
    def _launch(cfg: ParsedConfig) -> Launch:
        run = cfg.state.get("launch")
        return run if isinstance(run, Launch) else launch(cfg.context)

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        cwd = cfg.context.cwd
        refs: list[FileRef] = []
        seen: set[tuple[str, str]] = set()
        uses = model.file_uses(self._commands(cfg), cfg.facets.ntasks)
        for use in uses:
            if use.direction != "in" or (use.role, use.name) in seen:
                continue
            seen.add((use.role, use.name))
            refs.append(self._ref(cwd, use))
            if use.series:
                for name in _series_members(_join(cwd, use.name)):
                    if (use.role, name) not in seen:
                        seen.add((use.role, name))
                        refs.append(self._ref(cwd, dataclasses.replace(use, name=name)))
        return refs

    @staticmethod
    def _ref(cwd: Path, use: model.FileUse) -> FileRef:
        path = _join(cwd, use.name)
        if use.fileset_suffix:
            return FileRef(
                role=use.role,
                kind="fileset",
                path=_posix(path.parent),
                pattern=path.name + use.fileset_suffix,
                direction=use.direction,
                exists=path.parent.is_dir(),
                ref=use.name,
                source="config",
            )
        return FileRef(
            role=use.role,
            path=_posix(path),
            direction=use.direction,
            exists=path.is_file(),
            ref=use.name,
            source="config",
        )

    # -- build, logs, lineage -------------------------------------------------

    def build_info(self, cfg: ParsedConfig) -> BuildInfo:
        exe = _swan_exe(cfg.context.cwd, cfg.context.cmd)
        if exe is None:
            return BuildInfo()
        run = self._launch(cfg)
        return BuildInfo(
            executable=Executable(path=_posix(exe)),
            build_options=build_options(exe),
            info_source="executable",
            extra={"launcher": SWANRUN} if run.swanrun else None,
        )

    def _print_names(self, cfg: ParsedConfig) -> tuple[str, str | None]:
        """``(path while running, path after swanrun renamed it)`` of rank 0's PRINT."""
        run = self._launch(cfg)
        init = cfg.state.get("init")
        base = init.print if isinstance(init, InitFile) else "PRINT"
        if cfg.context.mode == "ingest":  # whichever SWAN (or swanrun) left behind
            saved = cfg.state.get("saved_print")
            return (saved if isinstance(saved, str) else base), None
        parallel = bool(run.ntasks and run.ntasks > 1)
        live = f"{base}-001" if parallel else base
        final = None
        if run.swanrun and run.name is not None:
            final = f"{run.name}.prt-001" if parallel else f"{run.name}.prt"
        return live, final

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        live, final = self._print_names(cfg)
        return [
            LogSource(role="stdout", kind="stdout"),
            LogSource(role="stderr", kind="stderr"),
            LogSource(
                role="print",
                kind="file",
                path=Path(live),
                final_path=Path(final) if final else None,
            ),
        ]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> PrintParser | ConsoleParser:
        if source.role == "print":
            start = cfg.facets.sim_start
            return PrintParser(start=datetime.fromisoformat(start) if start else None)
        return ConsoleParser()

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        cf, cwd = self._commands(cfg), cfg.context.cwd
        hints: list[LineageHint] = []
        for use in model.file_uses(cf, cfg.facets.ntasks):
            if use.direction != "in":
                continue
            if use.role == "hotstart":
                # a nonstationary run continues the hotfile's clock; a stationary one
                # only takes it as a first guess
                kind: LineageType = (
                    "initialized_from" if model.is_stationary_mode(cf) else "restart_from"
                )
            elif use.role == "nest" and use.command.startswith("BOU"):
                kind = "nested_in"  # BOUNDNEST1 NEST: written by a coarse SWAN run's NESTOUT
            else:
                continue
            path = _join(cwd, use.name)
            if use.fileset_suffix:
                if path.parent.is_dir():
                    hints.append(
                        LineageHint(
                            type=kind,
                            path=path.parent,
                            role=use.role,
                            pattern=path.name + use.fileset_suffix,
                        )
                    )
            elif path.is_file():
                hints.append(LineageHint(type=kind, path=path, role=use.role))
        return hints

    # -- after the run --------------------------------------------------------

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        report = PostRunReport(outputs=self._outputs(cfg))
        report.events.extend(self._errfile_events(cfg, outcome))
        # norm_end is also written after "No start of computation": only a fallback
        # for a run without PRINT, and never over an error
        events = [*outcome.events, *report.events]
        decided = any(e.type in ("finished", "fatal") for e in events)
        if not decided and self._fresh(cfg, NORM_END):
            report.events.append(Event(type="finished", data={"source": NORM_END}))
        header = next((e for e in outcome.events if e.type == "swan.header"), None)
        build = self.build_info(cfg)
        version = header.data.get("version") if header and header.data else None
        if isinstance(version, str):
            report.build = dataclasses.replace(build, source=SourceInfo(version=version))
        return report

    def _fresh(self, cfg: ParsedConfig, name: str) -> bool:
        path = cfg.context.cwd / name
        if not path.is_file():
            return False
        if cfg.context.mode != "run":
            return True
        before: dict[str, int | None] = cfg.state.get("before", {})
        return before.get(name, -1) != _mtime_ns(path)

    def _outputs(self, cfg: ParsedConfig) -> list[FileRef]:
        cwd = cfg.context.cwd
        refs: list[FileRef] = []
        seen: set[str] = set()
        for use in model.file_uses(self._commands(cfg), cfg.facets.ntasks):
            if use.direction != "out" or use.name in seen:
                continue
            seen.add(use.name)
            for name, pattern in _written_as(cwd, use):
                if pattern is not None:
                    members = sorted(_join(cwd, name).parent.glob(Path(pattern).name))
                    if not any(self._fresh_path(cfg, m) for m in members):
                        continue
                    refs.append(
                        FileRef(
                            role=use.role,
                            kind="fileset",
                            path=_posix(_join(cwd, name).parent),
                            pattern=Path(pattern).name,
                            direction="out",
                            exists=True,
                            ref=use.name,
                            source="config",
                        )
                    )
                elif self._fresh_path(cfg, _join(cwd, name)):
                    refs.append(
                        FileRef(
                            role=use.role,
                            path=_posix(_join(cwd, name)),
                            direction="out",
                            exists=True,
                            ref=use.name,
                            source="config",
                        )
                    )
        return refs

    def _fresh_path(self, cfg: ParsedConfig, path: Path) -> bool:
        if not path.is_file():
            return False
        if cfg.context.mode != "run":
            return True
        if path.parent != cfg.context.cwd:
            return True  # outside the watched directory: trust that it was written
        before: dict[str, int | None] = cfg.state.get("before", {})
        return before.get(path.name, -1) != _mtime_ns(path)

    def _errfile_events(self, cfg: ParsedConfig, outcome: RunOutcome) -> list[Event]:
        """First message of each fresh ``Errfile`` (``Errfile-NNN``, swanrun's ``.erf``),
        unless ``PRINT`` already reported it."""
        cwd = cfg.context.cwd
        run = self._launch(cfg)
        names = ["Errfile", *sorted(p.name for p in cwd.glob("Errfile-[0-9][0-9][0-9]"))]
        if run.name:
            names += [f"{run.name}.erf", *sorted(p.name for p in cwd.glob(f"{run.name}.erf-*"))]
        elif cfg.context.mode == "ingest":
            names += sorted(p.name for p in cwd.glob("*.erf*"))
        events: list[Event] = []
        known = {e.message for e in outcome.events if e.type == "fatal"}
        for name in names:
            if not self._fresh(cfg, name):
                continue
            try:
                text = (cwd / name).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                level, _, message = line.partition(":")
                message = message.strip()
                if not message or level.strip() not in ERROR_LEVELS:
                    continue
                if message not in known:
                    known.add(message)
                    events.append(
                        Event(
                            type="fatal",
                            message=message,
                            data={"source": name, "level": level.strip()},
                        )
                    )
                break  # the first error is the cause
        return events


ERROR_LEVELS = frozenset({"Error", "Severe error", "Terminating error"})


def _written_as(cwd: Path, use: model.FileUse) -> list[tuple[str, str | None]]:
    """Where SWAN actually writes an output named ``use.name``: ``(name, pattern)``."""
    if use.fileset_suffix:
        return [(use.name, use.name + use.fileset_suffix)]
    stem, dot, ext = use.name.rpartition(".")
    if dot and ext.lower() == "vtk":
        # VTK output: .vts (structured) or .vtu (unstructured), per time step in
        # nonstationary runs (<stem>_<time>.vt?) with a .pvd collection
        written: list[tuple[str, str | None]] = []
        for suffix in ("vts", "vtu", "pvd"):
            if (cwd / f"{stem}.{suffix}").is_file():
                written.append((f"{stem}.{suffix}", None))
            if suffix != "pvd" and any((cwd / stem).parent.glob(f"{Path(stem).name}_*.{suffix}")):
                written.append((f"{stem}_*.{suffix}", f"{stem}_*.{suffix}"))
        return written or [(use.name, None)]
    return [(use.name, None)]


def _saved_print(cwd: Path, base: str, stem: str | None) -> tuple[str | None, int | None]:
    """The PRINT file of a finished run and the number of MPI ranks it shows: SWAN
    writes ``PRINT`` when serial and ``PRINT-001`` ... per rank under MPI; swanrun
    renames them ``<name>.prt`` / ``<name>.prt-001`` ...."""
    names = [base] + ([f"{stem}.prt"] if stem else [])
    for name in names:
        ranks = sorted(cwd.glob(f"{glob.escape(name)}-[0-9][0-9][0-9]"))
        if ranks:
            return ranks[0].name, len(ranks)
        if (cwd / name).is_file():
            return name, 1
    return None, None


def _series_members(path: Path) -> list[str]:
    """The file names a ``READINP ... SERIES`` file lists, one per line (relative to the
    run directory, as SWAN opens them)."""
    try:
        if path.stat().st_size > MAX_COMMAND_BYTES:
            return []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [
        line.split()[0].strip("'\"").replace("\\", "/")
        for line in lines
        if line.strip() and not line.lstrip().startswith(("$", "!"))
    ]


def _unstructured_size(cwd: Path, g: model.Grid) -> tuple[int | None, int | None]:
    def first_int(path: Path, line_no: int, col: int) -> int | None:
        try:
            with path.open(encoding="ascii", errors="replace") as fh:
                for _ in range(line_no):
                    fh.readline()
                parts = fh.readline().split()
            return _int(parts[col]) if len(parts) > col else None
        except OSError:
            return None

    if g.unstructured_format == "triangle" and g.unstructured_base:
        base = cwd / g.unstructured_base
        return first_int(base.with_name(base.name + ".node"), 0, 0), first_int(
            base.with_name(base.name + ".ele"), 0, 0
        )
    if g.unstructured_format == "easymesh" and g.unstructured_base:
        base = cwd / g.unstructured_base
        return first_int(base.with_name(base.name + ".n"), 0, 0), first_int(
            base.with_name(base.name + ".e"), 0, 0
        )
    if g.unstructured_format == "adcirc":  # fort.14 line 2: NE NP
        return first_int(cwd / "fort.14", 1, 1), first_int(cwd / "fort.14", 1, 0)
    return None, None


def _triangle_bbox(path: Path) -> BBox | None:
    west = south = float("inf")
    east = north = float("-inf")
    try:
        with path.open(encoding="ascii", errors="replace") as fh:
            header = fh.readline().split()
            n = _int(header[0]) if header else None
            if n is None or n > MAX_BBOX_NODES:
                return None
            for _ in range(n):
                parts = fh.readline().split()
                x, y = float(parts[1]), float(parts[2])
                west, east = min(west, x), max(east, x)
                south, north = min(south, y), max(north, y)
    except (OSError, ValueError, IndexError):
        return None
    return BBox(west=west, south=south, east=east, north=north)
