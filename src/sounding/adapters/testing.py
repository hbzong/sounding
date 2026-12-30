# SPDX-License-Identifier: Apache-2.0
"""Contract checks for model adapters.

Use these in an adapter's own test suite (they need only the standard library)::

    from sounding.adapters.testing import assert_adapter_contract

    def test_contract(tmp_path):
        ctx = RunContext(cmd=("romsM", "ocean.in"), cwd=fixture_dir)
        assert_adapter_contract(RomsAdapter(), ctx, sample_logs={"stdout": lines})

The checks walk the adapter through the same call sequence the core uses (without
running a model) and report every broken rule from ``sounding.adapters.base``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import PurePath
from typing import Any, TypeVar

from sounding.adapters.base import (
    BuildInfo,
    ConfigFile,
    Event,
    FileRef,
    LineageHint,
    LogParser,
    LogSource,
    Metric,
    ModelAdapter,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.core.models import RecordError, to_json_dict

# Mirrors of patterns in spec/run-record.schema.json (kept in sync by a test).
ADAPTER_NAME_PATTERN = r"^[a-z][a-z0-9_-]*$"
ROLE_PATTERN = r"^[a-z][a-z0-9_.-]*$"
EVENT_TYPE_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$"
METRIC_NAME_PATTERN = r"^[A-Za-z0-9_.:/-]+$"

T = TypeVar("T")


class _Checker:
    def __init__(self) -> None:
        self.problems: list[str] = []

    def fail(self, message: str) -> None:
        self.problems.append(message)

    def call(self, label: str, fn: Callable[..., T], *args: Any) -> T | None:
        try:
            return fn(*args)
        except Exception as exc:
            self.fail(f"{label} raised {type(exc).__name__}: {exc}")
            return None

    def list_of(self, label: str, value: Any, cls: type[T]) -> list[T]:
        if not isinstance(value, list):
            self.fail(f"{label} must return a list, got {type(value).__name__}")
            return []
        good = [v for v in value if isinstance(v, cls)]
        if len(good) != len(value):
            self.fail(f"{label} must return only {cls.__name__} items")
        return good

    def role(self, label: str, role: str) -> None:
        if not re.match(ROLE_PATTERN, role):
            self.fail(f"{label}: role {role!r} must match {ROLE_PATTERN}")

    def absolute(self, label: str, path: PurePath | None) -> None:
        if path is not None and not path.is_absolute():
            self.fail(f"{label}: path {str(path)!r} must be absolute (resolve against cwd)")

    def encodable(self, label: str, obj: Any) -> None:
        try:
            json.dumps(to_json_dict(obj))
        except (RecordError, TypeError, ValueError) as exc:
            self.fail(f"{label}: cannot be encoded for the run record: {exc}")

    def config_files(self, label: str, files: Iterable[ConfigFile]) -> None:
        for i, f in enumerate(files):
            where = f"{label}[{i}]"
            self.role(where, f.role)
            if f.source == "file" and f.path is None:
                self.fail(f"{where}: source='file' requires a path")
            self.absolute(where, f.path)
            self.absolute(f"{where}.parent", f.parent)
            for owned in ("blob", "fingerprint", "size"):
                if getattr(f, owned) is not None:
                    self.fail(f"{where}: leave '{owned}' unset; the core fills it in")
            self.encodable(where, f)

    def file_refs(self, label: str, refs: Iterable[FileRef], directions: set[str]) -> None:
        for i, r in enumerate(refs):
            where = f"{label}[{i}]"
            self.role(where, r.role)
            self.absolute(where, r.path)
            if r.direction not in directions:
                self.fail(f"{where}: direction {r.direction!r} not allowed here")
            if r.kind == "fileset" and not r.pattern:
                self.fail(f"{where}: a fileset needs a pattern")
            if r.kind != "fileset" and r.pattern is not None:
                self.fail(f"{where}: pattern is only valid for filesets")
            for owned in ("fingerprint", "count"):
                if getattr(r, owned) is not None:
                    self.fail(f"{where}: leave '{owned}' unset; the core fills it in")
            self.encodable(where, r)

    def records(self, label: str, items: Iterable[Metric | Event]) -> None:
        for i, item in enumerate(items):
            where = f"{label}[{i}]"
            if item.time is not None:
                self.fail(f"{where}: leave 'time' unset; the core stamps it")
            if isinstance(item, Metric) and not re.match(METRIC_NAME_PATTERN, item.name):
                self.fail(f"{where}: metric name {item.name!r} must match {METRIC_NAME_PATTERN}")
            if isinstance(item, Event) and not re.match(EVENT_TYPE_PATTERN, item.type):
                self.fail(f"{where}: event type {item.type!r} must match {EVENT_TYPE_PATTERN}")
            self.encodable(where, item)


def check_adapter(
    adapter: Any,
    ctx: RunContext,
    *,
    sample_logs: Mapping[str, Sequence[str]] | None = None,
    exit_code: int = 0,
) -> list[str]:
    """Run ``adapter`` through the core's call sequence and return broken rules.

    ``sample_logs`` maps a log source role (e.g. ``"stdout"``) to lines to feed its
    parser. An empty list means the adapter satisfies the contract for this context.
    """
    c = _Checker()
    sample_logs = sample_logs or {}

    # Adapters are third-party code: check what they return, not what they declare.
    impl: Any = adapter
    if not isinstance(adapter, ModelAdapter):
        c.fail("adapter does not implement the ModelAdapter protocol")
        return c.problems
    if not isinstance(adapter.name, str) or not re.match(ADAPTER_NAME_PATTERN, adapter.name):
        c.fail(f"name {adapter.name!r} must match {ADAPTER_NAME_PATTERN}")
    if not isinstance(adapter.version, str) or not adapter.version:
        c.fail("version must be a non-empty string")

    # detect: must stay in range, also for a command it knows nothing about.
    for label, probe in (
        ("detect(ctx)", ctx),
        ("detect(empty command)", RunContext(cmd=(), cwd=ctx.cwd)),
    ):
        score = c.call(label, impl.detect, probe)
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1
        ):
            c.fail(f"{label} must return a float in [0, 1], got {score!r}")

    files = c.list_of(
        "discover_config",
        c.call("discover_config", impl.discover_config, ctx) or [],
        ConfigFile,
    )
    c.config_files("discover_config", files)

    cfg = c.call("parse_config", impl.parse_config, ctx, files)
    if not isinstance(cfg, ParsedConfig):
        if cfg is not None:
            c.fail("parse_config must return a ParsedConfig")
        return c.problems  # every later call needs it
    if cfg.context is not ctx:
        c.fail("parse_config must keep the RunContext it was given (cfg.context)")
    try:
        json.dumps(cfg.parsed)
    except (TypeError, ValueError) as exc:
        c.fail(f"parse_config: cfg.parsed must be JSON-serializable: {exc}")
    c.config_files("parse_config files", cfg.files)
    c.encodable("parse_config facets", cfg.facets)

    inputs = c.list_of(
        "discover_inputs",
        c.call("discover_inputs", impl.discover_inputs, cfg) or [],
        FileRef,
    )
    c.file_refs("discover_inputs", inputs, {"in", "inout"})

    build = c.call("build_info", impl.build_info, cfg)
    if build is not None:
        if not isinstance(build, BuildInfo):
            c.fail("build_info must return a BuildInfo")
        else:
            _check_build(c, "build_info", build)

    sources = c.list_of(
        "log_sources", c.call("log_sources", impl.log_sources, cfg) or [], LogSource
    )
    roles = [s.role for s in sources]
    if len(set(roles)) != len(roles):
        c.fail(f"log_sources roles must be unique, got {roles}")
    unknown = sorted(set(sample_logs) - set(roles))
    if unknown:
        c.fail(f"sample_logs has roles with no matching log source: {unknown}")

    events: list[Event] = []
    for source in sources:
        c.role(f"log_sources[{source.role}]", source.role)
        lines = list(sample_logs.get(source.role, []))
        first = _run_parser(c, impl, cfg, source, lines)
        second = _run_parser(c, impl, cfg, source, lines)
        if first is not None and second is not None and first != second:
            c.fail(f"log parser for {source.role!r} is not deterministic on the same lines")
        events.extend(r for r in first or [] if isinstance(r, Event))

    hints = c.list_of(
        "lineage_hints",
        c.call("lineage_hints", impl.lineage_hints, cfg) or [],
        LineageHint,
    )
    for i, hint in enumerate(hints):
        c.absolute(f"lineage_hints[{i}]", hint.path)

    outcome = RunOutcome(exit_code=exit_code, events=tuple(events))
    report = c.call("post_run", impl.post_run, cfg, outcome)
    if report is not None:
        if not isinstance(report, PostRunReport):
            c.fail("post_run must return a PostRunReport")
        else:
            outputs = c.list_of("post_run outputs", report.outputs, FileRef)
            c.file_refs("post_run outputs", outputs, {"out", "inout"})
            c.records("post_run events", c.list_of("post_run events", report.events, Event))
            if report.build is not None:
                _check_build(c, "post_run build", report.build)
            if report.config_files is not None:
                c.config_files("post_run config_files", report.config_files)
            if report.facets is not None:
                c.encodable("post_run facets", report.facets)
            if report.inputs is not None:
                refined = c.list_of("post_run inputs", report.inputs, FileRef)
                c.file_refs("post_run inputs", refined, {"in", "inout"})

    return c.problems


def assert_adapter_contract(
    adapter: Any,
    ctx: RunContext,
    *,
    sample_logs: Mapping[str, Sequence[str]] | None = None,
    exit_code: int = 0,
) -> None:
    """Like :func:`check_adapter`, but raise ``AssertionError`` listing every problem."""
    problems = check_adapter(adapter, ctx, sample_logs=sample_logs, exit_code=exit_code)
    if problems:
        raise AssertionError("adapter contract violated:\n  - " + "\n  - ".join(problems))


def _check_build(c: _Checker, label: str, build: BuildInfo) -> None:
    if build.executable is not None:
        c.absolute(f"{label}.executable", build.executable.path)
        if build.executable.fingerprint is not None:
            c.fail(f"{label}.executable: leave 'fingerprint' unset; the core fills it in")
    c.encodable(label, build)


def _run_parser(
    c: _Checker, adapter: Any, cfg: ParsedConfig, source: LogSource, lines: list[str]
) -> list[Metric | Event] | None:
    label = f"log_parser({source.role!r})"
    parser = c.call(label, adapter.log_parser, cfg, source)
    if parser is None:
        return None
    if not isinstance(parser, LogParser):
        c.fail(f"{label} must return an object with feed() and close()")
        return None
    out: list[Metric | Event] = []
    for n, line in enumerate(lines, 1):
        got = c.call(f"{label}.feed (line {n})", parser.feed, line)
        if got is not None:
            out.extend(c.list_of(f"{label}.feed", got, (Metric, Event)))  # type: ignore[arg-type]
    got = c.call(f"{label}.close", parser.close)
    if got is not None:
        out.extend(c.list_of(f"{label}.close", got, (Metric, Event)))  # type: ignore[arg-type]
    c.records(label, out)
    return out
