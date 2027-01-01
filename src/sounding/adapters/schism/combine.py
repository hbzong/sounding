# SPDX-License-Identifier: Apache-2.0
"""The ``schism-combine`` adapter: SCHISM's ``combine_hotstart7`` utility.

A SCHISM run writes one hotstart file per compute rank (``outputs/hotstart_<rank>_<step>.nc``).
To restart, ``combine_hotstart7 -i <step>``, run inside ``outputs/``, merges them into
``hotstart_it=<step>.nc``, which is then copied or linked to ``hotstart.nc``. That file
is written by no model run, so a restart cannot be traced to the run it continues by
its content alone. Recording the combine step as a run of its own closes the chain::

    restart run  --restart_from-->  combine run  --restart_from-->  original run
    (hotstart.nc = combined file)   (per-rank hotstart set of one step)

Usage: ``sounding run -- combine_hotstart7 -i 576`` in the ``outputs/`` directory.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from sounding import __version__
from sounding.adapters.base import (
    BuildInfo,
    ConfigFile,
    FileRef,
    LineageHint,
    LogSource,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.adapters.schism.log import ConsoleParser
from sounding.core.command import find_executable
from sounding.core.models import Executable

#: The hotstart combiner (v7 writes NetCDF ``hotstart_it=<step>.nc``).
EXECUTABLE_RE = re.compile(r"^combine_hotstart7(\.exe)?$")
_ITERATION_RE = re.compile(r"^--iteration=(\d+)$|^-i(\d+)$")


def _posix(path: Path) -> PurePosixPath:
    return PurePosixPath(path.as_posix())


def iteration(cmd: tuple[str, ...]) -> int | None:
    """The step given as ``-i N``, ``-iN``, ``--iteration N`` or ``--iteration=N``."""
    for i, token in enumerate(cmd):
        m = _ITERATION_RE.match(token)
        if m:
            return int(m.group(1) or m.group(2))
        if token in ("-i", "--iteration") and i + 1 < len(cmd) and cmd[i + 1].isdigit():
            return int(cmd[i + 1])
    return None


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


class SchismCombineAdapter:
    name = "schism-combine"
    version = __version__

    def detect(self, ctx: RunContext) -> float:
        named = any(EXECUTABLE_RE.match(Path(t).name) for t in ctx.cmd)
        return 0.9 if named else 0.0

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        return []  # all it needs is on the command line

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        step = iteration(ctx.cmd)
        cfg = ParsedConfig(context=ctx, files=files)
        if step is not None:
            cfg.parsed = {"main": {"iteration": step}}
            cfg.state["step"] = step
            out = self._output(ctx.cwd, step)
            cfg.state["output_before"] = _mtime_ns(out) if ctx.mode == "run" else None
        return cfg

    @staticmethod
    def _rank_pattern(step: int) -> str:
        return f"hotstart_[0-9]*_{step}.nc"  # as the SCHISM adapter names the output set

    @staticmethod
    def _output(cwd: Path, step: int) -> Path:
        return cwd / f"hotstart_it={step}.nc"

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        step, cwd = cfg.state.get("step"), cfg.context.cwd
        if not isinstance(step, int):
            return []
        return [
            FileRef(
                role=role,
                kind="fileset",
                path=_posix(cwd),
                pattern=pattern,
                direction="in",
                exists=any(cwd.glob(pattern)),
                source="config",
            )
            for role, pattern in (
                ("hotstart", self._rank_pattern(step)),
                ("local_to_global", "local_to_global_[0-9]*"),
            )
        ]

    def build_info(self, cfg: ParsedConfig) -> BuildInfo:
        exe = find_executable(cfg.context.cmd, cfg.context.cwd)
        return BuildInfo(executable=Executable(path=_posix(exe))) if exe else BuildInfo()

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [LogSource(role="stdout", kind="stdout"), LogSource(role="stderr", kind="stderr")]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> ConsoleParser:
        return ConsoleParser()

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        step = cfg.state.get("step")
        if not isinstance(step, int):
            return []
        return [
            LineageHint(
                type="restart_from",
                path=cfg.context.cwd,
                pattern=self._rank_pattern(step),
                role="hotstart",
            )
        ]

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        step = cfg.state.get("step")
        if not isinstance(step, int):
            return PostRunReport()
        out = self._output(cfg.context.cwd, step)
        now = _mtime_ns(out)
        if now is None or (cfg.context.mode == "run" and now == cfg.state.get("output_before")):
            return PostRunReport()
        return PostRunReport(
            outputs=[
                FileRef(
                    role="hotstart",
                    path=_posix(out),
                    direction="out",
                    exists=True,
                    ref=out.name,
                    source="config",
                )
            ]
        )
