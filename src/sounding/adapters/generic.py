# SPDX-License-Identifier: Apache-2.0
"""The generic adapter: works with any command, knows nothing about the model.

It is the fallback when no model adapter recognizes the command. It records the
executable and keeps stdout/stderr as log sources; configs, inputs and outputs come only
from what the user declares on the command line (handled by the core).
"""

from __future__ import annotations

from pathlib import PurePosixPath

from sounding import __version__
from sounding.adapters.base import (
    BuildInfo,
    ConfigFile,
    Event,
    FileRef,
    LineageHint,
    LogSource,
    Metric,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.core.command import find_executable
from sounding.core.models import Executable

#: Score returned for every command, so any real model adapter wins.
FALLBACK_SCORE = 0.01


class _NullParser:
    def feed(self, line: str) -> list[Metric | Event]:
        return []

    def close(self) -> list[Metric | Event]:
        return []


class GenericAdapter:
    name = "generic"
    version = __version__

    def detect(self, ctx: RunContext) -> float:
        return FALLBACK_SCORE

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        return []

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        return ParsedConfig(context=ctx, files=files)

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        return []

    def build_info(self, cfg: ParsedConfig) -> BuildInfo:
        exe = find_executable(cfg.context.cmd, cfg.context.cwd)
        if exe is None:
            return BuildInfo()
        return BuildInfo(executable=Executable(path=PurePosixPath(exe)))

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [LogSource(role="stdout", kind="stdout"), LogSource(role="stderr", kind="stderr")]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> _NullParser:
        return _NullParser()

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        return []

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        return PostRunReport()
