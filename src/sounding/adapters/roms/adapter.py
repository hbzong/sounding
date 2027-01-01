# SPDX-License-Identifier: Apache-2.0
"""The ROMS adapter: input-script tree, input/output files, facets, lineage hints, and
the stdout parser (``log.py``).

After the run, the ``roms.header`` event from stdout decides which sub-scripts were
active (CPP options), fills in the build (version, revision, compiler, options), drops
inputs ROMS generated analytically (``ANA_GRID``, ``ANA_INITIAL``), adds output files
the log reports as created, and sets ``ntasks`` from the real number of MPI nodes.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from sounding import __version__
from sounding.adapters.base import (
    BuildInfo,
    ConfigFile,
    Event,
    Facets,
    FileRef,
    LineageHint,
    LogSource,
    Metric,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.adapters.roms import keywords as kw
from sounding.adapters.roms.config import InputScript, parse
from sounding.adapters.roms.log import RomsLogParser
from sounding.core.command import LAUNCHERS, find_executable, launcher_args
from sounding.core.models import CompilerInfo, Executable, GridFacet, LineageType, SourceInfo

#: ROMS executables as built by the ROMS build scripts (M: MPI, O: OpenMP, S: serial,
#: G: debug), and COAWST's.
EXECUTABLE_RE = re.compile(r"^(roms|ocean|coawst)[MOSG]?$")
#: Scripts larger than this are not parsed (real ones are well below 1 MiB).
MAX_SCRIPT_BYTES = 4 * 1024 * 1024
_SNIFF_BYTES = 64 * 1024
_ROMS_KEY_RE = re.compile(rb"^\s*(Ngrids|VARNAME|INPname\(\w+\))\s*==?", re.MULTILINE)
#: ROMS truncated Julian day 0 (TIME_REF = -2).
_TJD_EPOCH = datetime(1968, 5, 23)  # noqa: DTZ001 (model time: no zone)

#: Inputs that ROMS does not read when an analytical option replaces them. A restart
#: (NRREC != 0) still reads ININAME under ANA_INITIAL (ROMS/Nonlinear/initial.F).
ANALYTICAL_INPUTS = {"ANA_GRID": "grid", "ANA_INITIAL": "ini"}

_PARSED_ROLES = frozenset(
    {"main", "coupling"} | {s.role for s in kw.SUBSCRIPTS.values() if s.parse}
)


class _NoParser:
    def feed(self, line: str) -> list[Metric | Event]:
        return []

    def close(self) -> list[Metric | Event]:
        return []


# ------------------------------------------------------------------------ helpers


def _read_script(path: Path) -> InputScript | None:
    try:
        if not path.is_file() or path.stat().st_size > MAX_SCRIPT_BYTES:
            return None
        return parse(path.read_bytes().decode("utf-8", errors="replace"))
    except OSError:
        return None


def _resolve(token: str, cwd: Path) -> Path:
    """ROMS opens relative names from its working directory, not the script's."""
    path = Path(token).expanduser()
    return path if path.is_absolute() else cwd / path


def _posix(path: Path) -> PurePosixPath:
    return PurePosixPath(path.as_posix())


def _is_on(script: InputScript, key: str) -> bool:
    return any(v is True for v in script.values(key))


def _per_grid(values: list[Any], grid: int, default: Any = None) -> Any:
    """Value for grid ``grid`` (1-based); ROMS repeats the last value if too few."""
    if not values:
        return default
    return values[min(grid, len(values)) - 1]


def _ngrids(script: InputScript) -> int:
    value = script.first("Ngrids", 1)
    return value if isinstance(value, int) and value > 0 else 1


def _files(
    script: InputScript, key: str, per_grid_key: str | None, ngrids: int, cwd: Path
) -> Iterator[tuple[int, Path, str]]:
    """``(grid, path, as_written)`` for every file named by ``key``."""
    entry = script.get(key)
    if entry is None:
        return
    per = script.first(per_grid_key, 1) if per_grid_key else 1
    per = per if isinstance(per, int) and per > 0 else 1
    for i, group in enumerate(entry.entries):
        grid = min(i // per + 1, ngrids)
        for token in group:
            yield grid, _resolve(token, cwd), token


def _scripts(cfg: ParsedConfig) -> dict[str, InputScript]:
    scripts = cfg.state.get("scripts")
    return scripts if isinstance(scripts, dict) else {}


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _model_datetime(when: datetime) -> str:
    return when.isoformat(timespec="seconds")  # strftime("%Y") drops zeros before 1000


def _reference_time(time_ref: Any) -> datetime | None:
    """ROMS TIME_REF: -2 truncated Julian days; 0 year 1 (proleptic Gregorian);
    yyyymmdd.dd a date. -1 (360-day calendar) is not supported here."""
    if time_ref == -2:
        return _TJD_EPOCH
    if time_ref == 0:
        return datetime(1, 1, 1)  # noqa: DTZ001 (model time)
    if isinstance(time_ref, (int, float)) and time_ref > 10000101:
        day = int(time_ref)
        try:
            date = datetime.strptime(str(day), "%Y%m%d")  # noqa: DTZ007
        except ValueError:
            return None
        return date + timedelta(days=float(time_ref) - day)
    return None


# ------------------------------------------------------------------------ adapter


class RomsAdapter:
    name = "roms"
    version = __version__

    # -- detection and config tree --------------------------------------------

    @staticmethod
    def _exe_index(cmd: tuple[str, ...]) -> int | None:
        for i, token in enumerate(cmd):
            if EXECUTABLE_RE.match(Path(token).name):
                return i
        return None

    def _main_script(self, ctx: RunContext) -> tuple[Path, str | None] | None:
        """``(path, as_written)`` of the top-level script; ``as_written`` is None for
        stdin. ROMS takes the script from its argument, else from stdin."""
        start = self._exe_index(ctx.cmd)
        if start is None:
            start = next((i for i, t in enumerate(ctx.cmd) if Path(t).name not in LAUNCHERS), 0)
        args = [t for t in ctx.cmd[start + 1 :] if not t.startswith("-")]
        for token in reversed(args):
            path = _resolve(token, ctx.cwd)
            if path.is_file():
                return path, token
        if ctx.stdin is not None and ctx.stdin.is_file():
            return ctx.stdin, None
        return None

    @staticmethod
    def _looks_like_roms(path: Path) -> bool:
        try:
            with path.open("rb") as fh:
                return _ROMS_KEY_RE.search(fh.read(_SNIFF_BYTES)) is not None
        except OSError:
            return False

    def detect(self, ctx: RunContext) -> float:
        if not ctx.cmd:
            return 0.0
        named = self._exe_index(ctx.cmd) is not None
        main = self._main_script(ctx)
        roms_script = main is not None and self._looks_like_roms(main[0])
        if named:
            return 0.95 if roms_script else 0.9
        return 0.6 if roms_script else 0.0

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        main = self._main_script(ctx)
        if main is None:
            return []
        path, written = main
        script = _read_script(path)
        coupling = script is not None and any(k in script.entries for k in kw.COUPLING_CHILDREN)
        top = ConfigFile(
            role="coupling" if coupling else "main",
            source="stdin" if written is None else "file",
            path=_posix(path),
            ref=written,
        )
        files = [top]
        visited = {path.resolve()}
        if script is None:
            return files
        if not coupling:
            self._walk(script, path, ctx.cwd, files, visited)
            return files
        for key, (role, adapter) in kw.COUPLING_CHILDREN.items():
            entry = script.get(key)
            if entry is None or not entry.tokens:
                continue
            child = _resolve(entry.tokens[0], ctx.cwd)
            files.append(
                ConfigFile(
                    role=role,
                    path=_posix(child),
                    ref=entry.tokens[0],
                    parent=_posix(path),
                    active=role == "main" or child.is_file(),
                    adapter=adapter,
                )
            )
            if role == "main" and child.resolve() not in visited:
                visited.add(child.resolve())
                sub = _read_script(child)
                if sub is not None:
                    self._walk(sub, child, ctx.cwd, files, visited)
        return files

    def _walk(
        self,
        script: InputScript,
        path: Path,
        cwd: Path,
        files: list[ConfigFile],
        visited: set[Path],
    ) -> None:
        for key, spec in kw.SUBSCRIPTS.items():
            entry = script.get(key)
            if entry is None or not entry.tokens:
                continue
            child = _resolve(entry.tokens[0], cwd)
            exists = child.is_file()
            files.append(
                ConfigFile(
                    role=spec.role,
                    path=_posix(child),
                    ref=entry.tokens[0],
                    parent=_posix(path),
                    # Before the run the CPP options are unknown: a referenced file that
                    # exists is assumed to be used. post_run corrects this from the log.
                    active=spec.cpp is None or exists,
                    exists=exists,
                )
            )
            resolved = child.resolve() if exists else child
            if spec.parse and exists and resolved not in visited:
                visited.add(resolved)
                sub = _read_script(child)
                if sub is not None:
                    self._walk(sub, child, cwd, files, visited)

    # -- parsing --------------------------------------------------------------

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        scripts: dict[str, InputScript] = {}
        for f in files:
            if f.role not in _PARSED_ROLES or f.role in scripts or not f.exists:
                continue
            path = ctx.stdin if f.source == "stdin" else (Path(f.path) if f.path else None)
            script = _read_script(path) if path is not None else None
            if script is not None:
                scripts[f.role] = script
        cfg = ParsedConfig(
            context=ctx,
            files=files,
            parsed={role: s.to_dict() for role, s in scripts.items()},
            state={"scripts": scripts},
        )
        main = scripts.get("main")
        if main is not None:
            cfg.facets = self._facets(ctx, main)
        if main is not None and ctx.mode == "run":  # ingest: every existing output counts
            cfg.state["outputs_before"] = {
                str(p): _mtime_ns(p) for p in self._output_candidates(cfg)
            }
        return cfg

    def _facets(self, ctx: RunContext, main: InputScript) -> Facets:
        facets = Facets()
        ngrids = _ngrids(main)
        lm, mm, n, dt = (main.values(k) for k in ("Lm", "Mm", "N", "DT"))
        grids = []
        for g in range(1, ngrids + 1):
            dims = {k: _per_grid(v, g) for k, v in (("Lm", lm), ("Mm", mm), ("N", n))}
            if not all(isinstance(v, int) for v in dims.values()):
                return facets  # template or broken script: no grid facts
            step = _per_grid(dt, g)
            grids.append(
                GridFacet(
                    type="structured",
                    dims=dims,
                    n_horizontal=dims["Lm"] * dims["Mm"],
                    n_vertical=dims["N"],
                    dt_s=float(step) if isinstance(step, (int, float)) else None,
                )
            )
        facets.grids = grids
        ref = _reference_time(main.first("TIME_REF"))
        dstart, ntimes = main.first("DSTART"), main.first("NTIMES")
        if ref is not None and isinstance(dstart, (int, float)):
            start = ref + timedelta(days=float(dstart))
            facets.sim_start = _model_datetime(start)
            if isinstance(ntimes, int) and grids[0].dt_s is not None:
                facets.sim_end = _model_datetime(start + timedelta(seconds=ntimes * grids[0].dt_s))
        tiles_i, tiles_j = main.first("NtileI"), main.first("NtileJ")
        exe = self._exe_index(ctx.cmd)
        mpi = bool(launcher_args(ctx.cmd)) or (
            exe is not None and Path(ctx.cmd[exe]).name.endswith("M")
        )
        if mpi and isinstance(tiles_i, int) and isinstance(tiles_j, int):
            facets.ntasks = tiles_i * tiles_j  # ROMS requires NtileI*NtileJ MPI ranks
        return facets

    # -- files ----------------------------------------------------------------

    def _active(self, cfg: ParsedConfig, role: str) -> bool:
        return any(f.role == role and f.active and f.exists for f in cfg.files)

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        scripts, cwd = _scripts(cfg), cfg.context.cwd
        main = scripts.get("main")
        if main is None:
            return []
        ngrids = _ngrids(main)
        refs: list[FileRef] = []
        tables: list[tuple[InputScript, dict[str, kw.FileKeyword]]] = [(main, kw.MAIN_INPUTS)]
        assim = scripts.get("assimilation")
        if assim is not None and self._active(cfg, "assimilation"):
            tables.append((assim, kw.ASSIMILATION_FILES))
        seen: set[tuple[str, Path]] = set()
        for script, table in tables:
            for key, spec in table.items():
                if spec.direction == "out" or (key == "NGCNAME" and ngrids == 1):
                    continue
                for grid, path, written in _files(script, key, spec.per_grid, ngrids, cwd):
                    exists = path.is_file()
                    wanted = (
                        spec.switches is None
                        or exists
                        or any(_is_on(script, s) for s in spec.switches)
                    )
                    if not wanted or (spec.role, path) in seen:
                        continue
                    seen.add((spec.role, path))
                    refs.append(
                        FileRef(
                            role=spec.role,
                            path=_posix(path),
                            direction=spec.direction,
                            exists=exists,
                            ref=written,
                            grid=grid,
                            source="config",
                        )
                    )
        return refs

    def _output_specs(self, cfg: ParsedConfig) -> Iterator[tuple[str, int, Path, str, int, str]]:
        """``(role, grid, path, as_written, split, direction)`` of possible outputs."""
        scripts, cwd = _scripts(cfg), cfg.context.cwd
        main = scripts.get("main")
        if main is None:
            return
        ngrids = _ngrids(main)
        for key, out in kw.MAIN_OUTPUTS.items():
            for grid, path, written in _files(main, key, None, ngrids, cwd):
                split = _per_grid(main.values(out.split), grid, 0) if out.split else 0
                yield out.role, grid, path, written, split if isinstance(split, int) else 0, "out"
        assim = scripts.get("assimilation")
        if assim is not None and self._active(cfg, "assimilation"):
            for key, spec in kw.ASSIMILATION_FILES.items():
                if spec.direction != "in":
                    for grid, path, written in _files(assim, key, None, ngrids, cwd):
                        yield spec.role, grid, path, written, 0, spec.direction

    @staticmethod
    def _split_pattern(path: Path) -> str:
        return f"{path.stem}_[0-9][0-9][0-9][0-9]{path.suffix}"

    def _output_candidates(self, cfg: ParsedConfig) -> list[Path]:
        paths: list[Path] = []
        for _, _, path, _, split, _ in self._output_specs(cfg):
            if split > 0:
                paths += sorted(path.parent.glob(self._split_pattern(path)))
            else:
                paths.append(path)
        return paths

    def _outputs(self, cfg: ParsedConfig) -> list[FileRef]:
        before = cfg.state.get("outputs_before", {})

        def written_by_run(path: Path) -> bool:
            now = _mtime_ns(path)
            return now is not None and before.get(str(path)) != now

        refs: list[FileRef] = []
        for role, grid, path, written, split, direction in self._output_specs(cfg):
            common = {"role": role, "direction": direction, "grid": grid, "source": "config"}
            if split > 0:
                members = list(path.parent.glob(self._split_pattern(path)))
                if any(written_by_run(m) for m in members):
                    refs.append(
                        FileRef(
                            path=_posix(path.parent),
                            kind="fileset",
                            pattern=self._split_pattern(path),
                            exists=True,
                            **common,  # type: ignore[arg-type]
                        )
                    )
            elif written_by_run(path) or (direction == "inout" and path.is_file()):
                refs.append(
                    FileRef(path=_posix(path), exists=True, ref=written, **common)  # type: ignore[arg-type]
                )
        return refs

    # -- the rest -------------------------------------------------------------

    def build_info(self, cfg: ParsedConfig) -> BuildInfo:
        exe = find_executable(cfg.context.cmd, cfg.context.cwd)
        if exe is None:
            return BuildInfo()
        return BuildInfo(executable=Executable(path=_posix(exe)))

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [LogSource(role="stdout", kind="stdout"), LogSource(role="stderr", kind="stderr")]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> RomsLogParser | _NoParser:
        if source.kind != "stdout":
            return _NoParser()  # stderr holds compiler-runtime messages, not ROMS output
        main = _scripts(cfg).get("main")
        ref = _reference_time(main.first("TIME_REF")) if main is not None else None
        return RomsLogParser(time_ref=ref)

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        main = _scripts(cfg).get("main")
        if main is None:
            return []
        nrrec = main.first("NRREC", 0)
        kind: LineageType = (
            "restart_from" if isinstance(nrrec, int) and nrrec != 0 else "initialized_from"
        )
        cwd = cfg.context.cwd
        return [
            LineageHint(type=kind, path=path, role="ini")
            for _, path, _ in _files(main, "ININAME", None, _ngrids(main), cwd)
            if path.is_file()
        ]

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        report = PostRunReport(outputs=self._outputs(cfg))
        header = self._header(outcome)
        report.outputs += self._created_files(cfg, outcome, report.outputs)
        if header is None:
            return report
        options = header.get("cpp_options")
        build = self.build_info(cfg)
        build.info_source = "log"
        build.source = SourceInfo(
            version=header.get("version"),
            repository=header.get("repository"),
            revision=header.get("revision"),
        )
        if header.get("compiler") or header.get("compiler_flags"):
            build.compiler = CompilerInfo(
                name=header.get("compiler"), flags=header.get("compiler_flags")
            )
        if isinstance(options, list):
            opts = {str(o).upper() for o in options}
            build.build_options = sorted(opts)
            report.config_files = [self._with_activity(f, opts) for f in cfg.files]
            dropped = {role for option, role in ANALYTICAL_INPUTS.items() if option in opts}
            main = _scripts(cfg).get("main")
            nrrec = main.first("NRREC", 0) if main is not None else 0
            if isinstance(nrrec, int) and nrrec != 0:
                dropped.discard("ini")  # restarting: the file is read
            if dropped:
                report.inputs = [r for r in self.discover_inputs(cfg) if r.role not in dropped]
        report.build = build
        nodes = header.get("nodes")
        if isinstance(nodes, int):
            report.facets = dataclasses.replace(cfg.facets, ntasks=nodes)
        elif "threads" in header and cfg.facets.ntasks is not None:
            report.facets = dataclasses.replace(cfg.facets, ntasks=None)  # not MPI
        return report

    @staticmethod
    def _header(outcome: RunOutcome) -> dict[str, Any] | None:
        for event in outcome.events:
            if event.type == "roms.header" and event.data:
                return event.data
        return None

    @staticmethod
    def _created_files(
        cfg: ParsedConfig, outcome: RunOutcome, known: list[FileRef]
    ) -> list[FileRef]:
        """Output files the log reports as created but the config did not predict."""
        covered = {Path(r.path) for r in known}
        covered |= {
            Path(r.path) / m.name
            for r in known
            if r.kind == "fileset" and r.pattern
            for m in Path(r.path).glob(r.pattern)
        }
        refs: list[FileRef] = []
        for event in outcome.events:
            if event.type != "file_create" or not event.data:
                continue
            path = _resolve(str(event.data.get("path", "")), cfg.context.cwd)
            if path in covered or not path.is_file():
                continue
            covered.add(path)
            kind = str(event.data.get("kind", "output")).split()[0].lower()
            refs.append(
                FileRef(
                    role=re.sub(r"[^a-z0-9_.-]", "_", kind) or "output",
                    path=_posix(path),
                    direction="out",
                    exists=True,
                    grid=event.grid,
                    source="log",
                )
            )
        return refs

    @staticmethod
    def _with_activity(f: ConfigFile, options: set[str]) -> ConfigFile:
        spec = next((s for s in kw.SUBSCRIPTS.values() if s.role == f.role), None)
        if spec is None or spec.cpp is None or not spec.cpp:
            return f  # main, varinfo, user files: unchanged
        return dataclasses.replace(f, active=bool(spec.cpp & options))
