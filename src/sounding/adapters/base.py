# SPDX-License-Identifier: Apache-2.0
"""The model adapter interface.

An adapter holds all knowledge about one numerical model (ROMS, SCHISM, SWAN, ...). The
core calls it in this order for every run::

    detect(ctx)                         -> confidence 0..1 (highest score wins)
    discover_config(ctx)                -> config files (a reference tree or fixed names)
    parse_config(ctx, files)            -> ParsedConfig (nested dict + facets)
    discover_inputs(cfg)                -> input FileRefs
    build_info(cfg)                     -> BuildInfo known before launch
    log_sources(cfg)                    -> where the model reports progress
    log_parser(cfg, source)             -> one stateful LogParser per source
    lineage_hints(cfg)                  -> "this input is a restart file", ...
    ---- model runs; parsers are fed line by line ----
    post_run(cfg, outcome)              -> PostRunReport (outputs, fatal events, refined
                                           build info and config activity)

Rules for adapter authors:

- **Never touch the model's data.** Return references; the core fingerprints them.
  Leave ``FileRef.fingerprint``, ``FileRef.count``, ``ConfigFile.blob``,
  ``ConfigFile.fingerprint`` and ``ConfigFile.size`` unset: the core fills them in.
- **Exceptions are allowed but cost information.** The core catches every exception
  from an adapter, logs a warning and carries on without that piece. The model run is
  never affected.
- **``detect`` must be cheap** (look at the command line and file names; do not parse
  large files) and should return 0.0 rather than raise.
- **One parser, two uses.** A ``LogParser`` receives lines one at a time, both live and
  when replaying a saved log for ``sounding ingest``. It must not depend on timing. The
  core stamps the wall-clock ``time`` on metrics and events read live; parsers leave it
  unset.
- **Post-run knowledge goes through events.** Facts only the log reveals (e.g. the CPP
  options in the ROMS stdout header) should be emitted as events (namespaced, e.g.
  ``roms.header``), so they are recorded and reach ``post_run`` via ``outcome.events``.
- **Coupled runs delegate.** A coupling adapter parses a child model's config by calling
  that model's adapter (via the registry) and sets ``ConfigFile.adapter``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from sounding.core.models import (
    BuildInfo,
    ConfigFile,
    Event,
    Facets,
    FileRef,
    LineageType,
    Metric,
    ProducerMode,
)

__all__ = [
    "BuildInfo",
    "ConfigFile",
    "Event",
    "Facets",
    "FileRef",
    "LineageHint",
    "LogParser",
    "LogSource",
    "Metric",
    "ModelAdapter",
    "ParsedConfig",
    "PostRunReport",
    "RunContext",
    "RunOutcome",
]


@dataclass(frozen=True, kw_only=True)
class RunContext:
    """What the core knows about a run before the model starts.

    New fields may be added in future versions; adapters must not construct it
    positionally.
    """

    cmd: tuple[str, ...]
    """The wrapped command line (empty when ingesting a run whose command is unknown)."""

    cwd: Path
    """Directory the model was launched from. Relative paths in configs resolve here."""

    stdin: Path | None = None
    """A readable file holding what the model receives on standard input (e.g. the
    ``ocean.in`` of ``romsM < ocean.in``), or None if stdin is a terminal or was not
    captured."""

    stdin_source: Path | None = None
    """Original path of the stdin redirect, when the core can determine it."""

    mode: ProducerMode = "run"


@dataclass(kw_only=True)
class ParsedConfig:
    """Result of ``parse_config``; passed back to every later adapter call."""

    context: RunContext
    files: list[ConfigFile]
    parsed: dict[str, Any] = field(default_factory=dict)
    """Adapter-defined, nested by role (``parsed["main"]``, ``parsed["biology"]``, ...).
    Must be JSON-serializable; it is stored as ``config.parsed`` in the run record."""

    facets: Facets = field(default_factory=Facets)
    state: dict[str, Any] = field(default_factory=dict)
    """Adapter-private working data (resolved paths, keyword tables, ...). Not recorded."""


@dataclass(frozen=True, kw_only=True)
class LogSource:
    """Where the model reports progress."""

    role: str
    """Recorded as ``logs[].role``, e.g. ``stdout``, ``mirror``, ``print``."""

    kind: Literal["stdout", "stderr", "file"]
    path: Path | None = None
    """For ``kind="file"``: the log file, absolute or relative to the run's cwd. It may
    not exist yet when the model starts."""

    final_path: Path | None = None
    """For ``kind="file"``: where the file ends up if it is renamed when the model exits
    (SWAN's ``swanrun`` renames ``PRINT`` to ``<name>.prt``). The core keeps following
    the file there and saves it from there once ``path`` is gone."""

    def __post_init__(self) -> None:
        if (self.kind == "file") != (self.path is not None):
            raise ValueError("LogSource: 'path' is required for kind='file' and only then")
        if self.final_path is not None and self.kind != "file":
            raise ValueError("LogSource: 'final_path' is only for kind='file'")


@runtime_checkable
class LogParser(Protocol):
    """Stateful parser for one log source."""

    def feed(self, line: str) -> list[Metric | Event]:
        """Consume one line (without its line terminator)."""
        ...

    def close(self) -> list[Metric | Event]:
        """The log has ended; flush anything still buffered."""
        ...


@dataclass(frozen=True, kw_only=True)
class LineageHint:
    """A claim that this run is related to whichever earlier run produced ``path``.

    The core resolves it to a ``run_id`` by matching the file's fingerprint against the
    outputs of earlier runs; unresolved hints are recorded with ``path`` only.
    """

    type: LineageType
    path: Path
    role: str | None = None
    pattern: str | None = None
    """For a file set (e.g. SCHISM per-rank hotstarts): a glob under the directory
    ``path``. It matches an earlier run's file set output with the same pattern."""


@dataclass(frozen=True, kw_only=True)
class RunOutcome:
    """What happened while the model ran, as seen by the core."""

    exit_code: int | None
    signal: str | None = None
    events: tuple[Event, ...] = ()
    """Every event emitted by the log parsers, in order."""


@dataclass(kw_only=True)
class PostRunReport:
    """Everything the adapter learns after the model exits. ``None`` means no change."""

    outputs: list[FileRef] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    """Additional events, e.g. ``fatal`` from SCHISM ``fatal.error`` or SWAN ``Errfile``."""

    build: BuildInfo | None = None
    """Replaces the pre-run build info (e.g. refined from the ROMS stdout header)."""

    config_files: list[ConfigFile] | None = None
    """Replaces ``cfg.files`` (e.g. ``active`` flags decided from build options)."""

    facets: Facets | None = None
    """Replaces the pre-run facets."""

    inputs: list[FileRef] | None = None
    """Replaces the pre-run inputs (e.g. dropping files a ROMS run generated analytically
    instead of reading). Inputs kept with the same role and path keep their pre-run
    fingerprint; new ones are fingerprinted after the run."""


@runtime_checkable
class ModelAdapter(Protocol):
    """Interface every model adapter implements. See the module docstring for rules."""

    name: str
    """Lower-case adapter name, e.g. ``roms``; recorded as ``model.adapter``."""

    version: str
    """Recorded as ``model.adapter_version``."""

    def detect(self, ctx: RunContext) -> float: ...

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]: ...

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig: ...

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]: ...

    def build_info(self, cfg: ParsedConfig) -> BuildInfo: ...

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]: ...

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> LogParser: ...

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]: ...

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport: ...
