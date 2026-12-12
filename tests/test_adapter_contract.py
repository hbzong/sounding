# SPDX-License-Identifier: Apache-2.0
"""Tests for the adapter interface (sounding.adapters.base) and its contract checks."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from sounding.adapters import testing as contract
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
from sounding.core.models import Executable, GridFacet

SCHEMA = json.loads(
    (Path(__file__).resolve().parent.parent / "spec" / "run-record.schema.json").read_text()
)


# --------------------------------------------------------------------- toy adapter


class ToyParser:
    """Parses 'step N energy X', 'BUILD a,b' and 'FATAL message' lines."""

    def feed(self, line: str) -> list[Metric | Event]:
        parts = line.split()
        if len(parts) == 4 and parts[0] == "step" and parts[2] == "energy":
            return [Metric(name="energy", value=float(parts[3]), step=int(parts[1]))]
        if parts[:1] == ["BUILD"]:
            return [Event(type="toy.header", data={"options": parts[1].split(",")})]
        if parts[:1] == ["FATAL"]:
            return [Event(type="fatal", message=line[6:])]
        return []

    def close(self) -> list[Metric | Event]:
        return []


class ToyAdapter:
    """A minimal model: `toymodel toy.cfg`, KEY=VALUE config, logs to stdout and toy.log."""

    name = "toy"
    version = "1.0"

    def detect(self, ctx: RunContext) -> float:
        return 0.9 if any(Path(a).name == "toymodel" for a in ctx.cmd) else 0.0

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        name = ctx.cmd[1] if len(ctx.cmd) > 1 else "toy.cfg"
        path = ctx.cwd / name
        return [ConfigFile(role="main", path=PurePosixPath(path), ref=name, exists=path.exists())]

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        assert files[0].path is not None
        text = Path(files[0].path).read_text()
        values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        grid = GridFacet(
            type="structured",
            dims={"nx": int(values["NX"]), "ny": int(values["NY"])},
            dt_s=float(values["DT"]),
        )
        return ParsedConfig(
            context=ctx, files=files, parsed={"main": values}, facets=Facets(grids=[grid])
        )

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        path = cfg.context.cwd / cfg.parsed["main"]["GRID"]
        return [
            FileRef(role="grid", path=PurePosixPath(path), direction="in", exists=path.exists())
        ]

    def build_info(self, cfg: ParsedConfig) -> BuildInfo:
        exe = cfg.context.cwd / cfg.context.cmd[0]
        return BuildInfo(executable=Executable(path=PurePosixPath(exe)))

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [
            LogSource(role="stdout", kind="stdout"),
            LogSource(role="toylog", kind="file", path=Path("toy.log")),
        ]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> ToyParser:
        return ToyParser()

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        restart = cfg.parsed["main"].get("RESTART")
        if restart is None:
            return []
        return [LineageHint(type="restart_from", path=cfg.context.cwd / restart, role="rst")]

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        report = PostRunReport(
            outputs=[
                FileRef(
                    role="his",
                    kind="fileset",
                    path=PurePosixPath(cfg.context.cwd / "out"),
                    pattern="his_*.nc",
                    direction="out",
                    exists=True,
                )
            ]
        )
        for event in outcome.events:  # post-run knowledge arrives through events
            if event.type == "toy.header" and event.data is not None:
                report.build = BuildInfo(build_options=event.data["options"], info_source="log")
        err = cfg.context.cwd / "toy.err"
        if err.exists():
            report.events.append(Event(type="fatal", message=err.read_text().strip()))
        return report


SAMPLE_LOGS = {
    "stdout": ["BUILD MPI,SOLVE3D", "step 0 energy 1.5", "step 1 energy nan", "junk line"],
    "toylog": ["step 0 energy 1.5"],
}


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    (tmp_path / "toy.cfg").write_text("NX=10\nNY=20\nDT=30\nGRID=grid.nc\nRESTART=rst.nc\n")
    return RunContext(cmd=("./toymodel", "toy.cfg"), cwd=tmp_path)


def test_toy_adapter_satisfies_contract(ctx: RunContext) -> None:
    contract.assert_adapter_contract(ToyAdapter(), ctx, sample_logs=SAMPLE_LOGS)


def test_post_run_receives_parser_events(ctx: RunContext) -> None:
    adapter = ToyAdapter()
    cfg = adapter.parse_config(ctx, adapter.discover_config(ctx))
    parser = adapter.log_parser(cfg, LogSource(role="stdout", kind="stdout"))
    events = [
        r for line in SAMPLE_LOGS["stdout"] for r in parser.feed(line) if isinstance(r, Event)
    ]
    (ctx.cwd / "toy.err").write_text("disk full\n")
    report = adapter.post_run(cfg, RunOutcome(exit_code=0, events=tuple(events)))
    assert report.build is not None and report.build.build_options == ["MPI", "SOLVE3D"]
    assert [e.type for e in report.events] == ["fatal"]


# ------------------------------------------------------------- contract violations

_counter = itertools.count()
NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)


def _variant(**overrides: Callable[..., Any]) -> ToyAdapter:
    adapter = ToyAdapter()
    for name, fn in overrides.items():
        setattr(adapter, name, fn)
    return adapter


def _relative_config(ctx: RunContext) -> list[ConfigFile]:
    return [ConfigFile(role="main", path=PurePosixPath("toy.cfg"))]


def _blob_config(ctx: RunContext) -> list[ConfigFile]:
    files = ToyAdapter().discover_config(ctx)
    files[0].blob = "sha256:" + "0" * 64
    return files


def _unserializable(ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
    cfg = ToyAdapter().parse_config(ctx, files)
    cfg.parsed["bad"] = {1, 2}
    return cfg


def _input_with_fingerprint_field(cfg: ParsedConfig) -> list[FileRef]:
    refs = ToyAdapter().discover_inputs(cfg)
    refs[0].count = 3
    return refs


class _StampingParser(ToyParser):
    def feed(self, line: str) -> list[Metric | Event]:
        return [Metric(name="energy", value=1.0, time=NOW)]


class _NondeterministicParser(ToyParser):
    def feed(self, line: str) -> list[Metric | Event]:
        return [Metric(name="energy", value=float(next(_counter)))]


class _BadEventParser(ToyParser):
    def feed(self, line: str) -> list[Metric | Event]:
        return [Event(type="Bad Type")]


VIOLATIONS: dict[str, tuple[ToyAdapter, str]] = {
    "bad name": (_variant(name="Toy Model"), "name 'Toy Model' must match"),
    "empty version": (_variant(version=""), "version must be a non-empty string"),
    "detect out of range": (_variant(detect=lambda ctx: 2.0), "must return a float in [0, 1]"),
    "detect raises on empty command": (
        _variant(detect=lambda ctx: 1.0 if ctx.cmd[0] else 0.0),
        "detect(empty command) raised IndexError",
    ),
    "relative config path": (_variant(discover_config=_relative_config), "must be absolute"),
    "config blob set by adapter": (_variant(discover_config=_blob_config), "leave 'blob' unset"),
    "parsed not JSON": (_variant(parse_config=_unserializable), "must be JSON-serializable"),
    "output listed as input": (
        _variant(
            discover_inputs=lambda cfg: [
                FileRef(role="his", path=PurePosixPath("/x.nc"), direction="out", exists=False)
            ]
        ),
        "direction 'out' not allowed here",
    ),
    "core-owned count set": (
        _variant(discover_inputs=_input_with_fingerprint_field),
        "leave 'count' unset",
    ),
    "plain file with pattern": (
        _variant(
            discover_inputs=lambda cfg: [
                FileRef(
                    role="grid",
                    path=PurePosixPath("/g.nc"),
                    direction="in",
                    exists=False,
                    pattern="*.nc",
                )
            ]
        ),
        "pattern is only valid for filesets",
    ),
    "parser stamps time": (
        _variant(log_parser=lambda cfg, source: _StampingParser()),
        "leave 'time' unset",
    ),
    "parser not deterministic": (
        _variant(log_parser=lambda cfg, source: _NondeterministicParser()),
        "not deterministic",
    ),
    "bad event type": (
        _variant(log_parser=lambda cfg, source: _BadEventParser()),
        "event type 'Bad Type' must match",
    ),
    "duplicate log roles": (
        _variant(
            log_sources=lambda cfg: [
                LogSource(role="stdout", kind="stdout"),
                LogSource(role="stdout", kind="stderr"),
            ]
        ),
        "roles must be unique",
    ),
    "relative lineage path": (
        _variant(lineage_hints=lambda cfg: [LineageHint(type="restart_from", path=Path("rst.nc"))]),
        "lineage_hints[0]: path 'rst.nc' must be absolute",
    ),
    "post_run returns input direction": (
        _variant(
            post_run=lambda cfg, outcome: PostRunReport(
                outputs=[FileRef(role="g", path=PurePosixPath("/g"), direction="in", exists=True)]
            )
        ),
        "post_run outputs[0]: direction 'in' not allowed here",
    ),
    "post_run returns wrong type": (
        _variant(post_run=lambda cfg, outcome: {"outputs": []}),
        "post_run must return a PostRunReport",
    ),
}


@pytest.mark.parametrize(("adapter", "expected"), VIOLATIONS.values(), ids=VIOLATIONS.keys())
def test_violation_is_reported(ctx: RunContext, adapter: ToyAdapter, expected: str) -> None:
    problems = contract.check_adapter(adapter, ctx, sample_logs=SAMPLE_LOGS)
    assert any(expected in p for p in problems), problems


def test_parse_config_failure_stops_early(ctx: RunContext) -> None:
    def broken(ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        raise KeyError("NX")

    problems = contract.check_adapter(_variant(parse_config=broken), ctx)
    assert problems == ["parse_config raised KeyError: 'NX'"]


def test_non_adapter_is_rejected(ctx: RunContext) -> None:
    assert contract.check_adapter(object(), ctx) == [
        "adapter does not implement the ModelAdapter protocol"
    ]


def test_sample_logs_for_unknown_source(ctx: RunContext) -> None:
    problems = contract.check_adapter(ToyAdapter(), ctx, sample_logs={"mirror": ["x"]})
    assert any("no matching log source: ['mirror']" in p for p in problems)


def test_assert_adapter_contract_lists_problems(ctx: RunContext) -> None:
    with pytest.raises(AssertionError, match="name 'Toy Model' must match"):
        contract.assert_adapter_contract(_variant(name="Toy Model"), ctx)


# ------------------------------------------------------------------ interface types


def test_log_source_requires_path_only_for_files() -> None:
    with pytest.raises(ValueError, match="path"):
        LogSource(role="mirror", kind="file")
    with pytest.raises(ValueError, match="path"):
        LogSource(role="stdout", kind="stdout", path=Path("x"))


def test_contract_patterns_match_schema() -> None:
    defs = SCHEMA["$defs"]
    assert defs["role"]["pattern"] == contract.ROLE_PATTERN
    assert (
        SCHEMA["properties"]["model"]["properties"]["adapter"]["pattern"]
        == contract.ADAPTER_NAME_PATTERN
    )
    assert defs["event"]["properties"]["type"]["pattern"] == contract.EVENT_TYPE_PATTERN
    assert defs["metric"]["properties"]["name"]["pattern"] == contract.METRIC_NAME_PATTERN
