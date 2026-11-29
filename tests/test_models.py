# SPDX-License-Identifier: Apache-2.0
"""Tests for sounding.core.models: schema conformance, round-trips, and decode errors."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import types
import typing
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from sounding.core import models as m

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "run-records"
SCHEMA: dict[str, Any] = json.loads(
    (ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8")
)
VALIDATOR = Draft202012Validator(SCHEMA)
T0 = datetime(2026, 11, 26, 14, 3, 11, 204000, tzinfo=timezone.utc)


def _def_validator(name: str) -> Draft202012Validator:
    sub = {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{name}"}
    return Draft202012Validator(sub)


def _fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


def _minimal() -> m.RunRecord:
    return m.RunRecord(
        run_id="01JDQ7Z4X8K3M5N6P7Q8R9S0TV",
        project="demo",
        model=m.ModelInfo(adapter="generic", adapter_version="0.1.0"),
        producer=m.Producer(name="sounding", version="0.1.0.dev0", mode="run"),
        times=m.Times(created=T0),
    )


# ------------------------------------------------------------ schema <-> model drift

# Each dataclass and the JSON pointer of the schema object it mirrors.
SCHEMA_OBJECTS: dict[type, str] = {
    m.RunRecord: "",
    m.Producer: "/properties/producer",
    m.ModelInfo: "/properties/model",
    m.StatusDetail: "/properties/status_detail",
    m.Times: "/properties/times",
    m.Config: "/properties/config",
    m.Facets: "/$defs/facets",
    m.GridFacet: "/$defs/grid_facet",
    m.LogFile: "/$defs/log_file",
    m.BBox: "/$defs/facets/properties/bbox",
    m.ConfigFile: "/$defs/config_file",
    m.Fingerprint: "/$defs/fingerprint",
    m.Sampling: "/$defs/fingerprint/properties/sampling",
    m.NetCDFInfo: "/$defs/fingerprint/properties/netcdf",
    m.FileRef: "/$defs/file_ref",
    m.BuildInfo: "/$defs/build",
    m.Executable: "/$defs/build/properties/executable",
    m.SourceInfo: "/$defs/build/properties/source",
    m.CompilerInfo: "/$defs/build/properties/compiler",
    m.MPIInfo: "/$defs/build/properties/mpi",
    m.Execution: "/$defs/execution",
    m.PlatformInfo: "/$defs/execution/properties/platform",
    m.SchedulerInfo: "/$defs/execution/properties/scheduler",
    m.ContainerInfo: "/$defs/execution/properties/container",
    m.LineageLink: "/$defs/lineage_link",
    m.Metric: "/$defs/metric",
    m.Event: "/$defs/event",
}


def _resolve(pointer: str) -> dict[str, Any]:
    node: Any = SCHEMA
    for part in pointer.split("/")[1:]:
        node = node[part]
    return typing.cast(dict[str, Any], node)


def _all_dataclasses() -> set[type]:
    return {
        obj
        for obj in vars(m).values()
        if isinstance(obj, type) and dataclasses.is_dataclass(obj) and obj.__module__ == m.__name__
    }


def test_every_dataclass_is_mapped() -> None:
    assert _all_dataclasses() == set(SCHEMA_OBJECTS)


@pytest.mark.parametrize("cls", SCHEMA_OBJECTS, ids=lambda c: c.__name__)
def test_dataclass_matches_schema(cls: type) -> None:
    obj = _resolve(SCHEMA_OBJECTS[cls])
    assert obj.get("additionalProperties") is False, "mirrored schema objects must be strict"
    hints = typing.get_type_hints(cls)
    assert set(hints) == set(obj["properties"])
    for name in obj.get("required", []):
        args = typing.get_args(hints[name])
        nullable = type(None) in args and typing.get_origin(hints[name]) in (
            typing.Union,
            types.UnionType,
        )
        schema_type = obj["properties"][name].get("type")
        schema_nullable = isinstance(schema_type, list) and "null" in schema_type
        assert nullable == schema_nullable, f"{cls.__name__}.{name}: required-ness mismatch"


def test_schema_version_constant_matches_spec() -> None:
    assert SCHEMA["properties"]["schema_version"]["const"] == m.SCHEMA_VERSION


# ---------------------------------------------------------------------- round-trips

_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


def _normalize_timestamps(value: Any) -> Any:
    """Rewrite every UTC timestamp string into the canonical form the models emit."""
    if isinstance(value, dict):
        return {k: _normalize_timestamps(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_timestamps(v) for v in value]
    if isinstance(value, str) and _TS.match(value):
        return m.format_timestamp(m.parse_timestamp(value))
    return value


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.glob("*.json")))
def test_fixture_round_trip(name: str) -> None:
    raw = _fixture(name)
    record = m.RunRecord.from_dict(raw)
    out = record.to_dict()
    assert list(VALIDATOR.iter_errors(out)) == []
    assert out == _normalize_timestamps(raw)
    assert m.RunRecord.from_json(record.to_json()) == record


@pytest.mark.parametrize(
    ("filename", "cls", "definition"),
    [("metrics.jsonl", m.Metric, "metric"), ("events.jsonl", m.Event, "event")],
)
def test_jsonl_round_trip(filename: str, cls: Any, definition: str) -> None:
    validator = _def_validator(definition)
    for line in (FIXTURES / filename).read_text(encoding="utf-8").splitlines():
        obj = cls.from_json_line(line)
        out = json.loads(obj.to_json_line())
        assert list(validator.iter_errors(out)) == []
        assert out == _normalize_timestamps(json.loads(line))
        assert cls.from_json_line(obj.to_json_line()) == obj


def test_typed_fields_decode_to_python_types() -> None:
    record = m.RunRecord.from_dict(_fixture("roms-wc13-i4dvar-finished.json"))
    assert record.status is m.Status.FINISHED
    assert record.times.ended is not None and record.times.ended.tzinfo is timezone.utc
    assert record.inputs is not None
    assert record.inputs[0].path == PurePosixPath("/scratch/u1/wc13/Data/wc13_grd.nc")
    assert record.execution is not None and record.execution.scheduler is not None
    assert record.execution.scheduler.time_limit_s == 7200.0
    assert isinstance(record.execution.scheduler.time_limit_s, float)


def test_minimal_record_from_code_is_valid() -> None:
    out = _minimal().to_dict()
    assert list(VALIDATOR.iter_errors(out)) == []
    assert "name" not in out and "tags" not in out  # unknown values are omitted, not null


def test_status_is_terminal() -> None:
    assert not m.Status.CREATED.is_terminal
    assert not m.Status.RUNNING.is_terminal
    assert all(s.is_terminal for s in m.Status if s not in (m.Status.CREATED, m.Status.RUNNING))


# -------------------------------------------------------------------------- metrics


@pytest.mark.parametrize(
    ("value", "expected"), [(math.nan, "nan"), (math.inf, "inf"), (-math.inf, "-inf")]
)
def test_metric_nonfinite_values_become_null(value: float, expected: str) -> None:
    metric = m.Metric(name="kinetic_enrg", value=value, time=T0, step=48)
    assert metric.value is None and metric.nonfinite == expected
    out = metric.to_dict()
    assert out["value"] is None and out["nonfinite"] == expected
    assert _def_validator("metric").is_valid(out)


def test_metric_none_without_nonfinite_is_rejected() -> None:
    with pytest.raises(m.RecordError):
        m.Metric(name="x", value=None, time=T0)


def test_metric_value_null_is_written() -> None:
    line = m.Metric(name="x", value=math.nan, time=T0).to_json_line()
    assert '"value":null' in line


# ----------------------------------------------------------------------- timestamps


def test_format_timestamp_trims_zero_fraction() -> None:
    assert m.format_timestamp(T0) == "2026-11-26T14:03:11.204Z"
    assert m.format_timestamp(T0.replace(microsecond=0)) == "2026-11-26T14:03:11Z"


def test_format_timestamp_converts_to_utc() -> None:
    eastern = T0.astimezone(timezone(timedelta(hours=-5)))
    assert m.format_timestamp(eastern) == "2026-11-26T14:03:11.204Z"


def test_format_timestamp_rejects_naive() -> None:
    with pytest.raises(m.RecordError, match="naive"):
        m.format_timestamp(datetime(2026, 1, 1))  # noqa: DTZ001


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-11-26T14:03:11Z", T0.replace(microsecond=0)),
        ("2026-11-26T14:03:11.204Z", T0),
        ("2026-11-26T14:03:11.204000999Z", T0),  # nanoseconds truncated
        ("2026-11-26T09:03:11.204-05:00", T0),
    ],
)
def test_parse_timestamp(text: str, expected: datetime) -> None:
    parsed = m.parse_timestamp(text)
    assert parsed == expected and parsed.tzinfo is timezone.utc


@pytest.mark.parametrize("text", ["2026-11-26T14:03:11", "2026-13-01T00:00:00Z", "yesterday"])
def test_parse_timestamp_rejects_invalid(text: str) -> None:
    with pytest.raises(m.RecordError):
        m.parse_timestamp(text)


# --------------------------------------------------------------------- decode errors


def _patched(path: list[str | int], value: Any) -> dict[str, Any]:
    data = _fixture("roms-wc13-i4dvar-finished.json")
    node: Any = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["ranking"], 1, "unknown field"),
        (["name"], None, "null is not allowed"),
        (["status"], "DONE", "status: expected one of"),
        (["times", "created"], "2026-11-26T14:10:02", "times.created: invalid timestamp"),
        (["inputs", 0, "fingerprint", "tier"], "1", r"inputs\[0\]\.fingerprint\.tier"),
        (["inputs", 0, "fingerprint", "tier"], True, "tier: expected one of"),
        (["inputs", 0, "fingerprint", "size"], True, "expected an integer"),
        (["inputs", 0, "fingerprint", "size"], 1.5, "expected an integer"),
        (["inputs", 0, "direction"], "both", "direction: expected one of"),
        (["facets", "grids"], {"type": "structured"}, "facets.grids: expected an array"),
        (["facets", "grids", 0, "type"], "spectral", r"facets\.grids\[0\]\.type: expected one of"),
        (["tags", "experiment"], 3, r"tags\.experiment: expected a string"),
        (["config", "files", 0, "active"], "yes", "expected a boolean"),
        (["model"], "roms", "model: expected an object"),
    ],
)
def test_decode_errors_name_the_field(path: list[str | int], value: Any, message: str) -> None:
    with pytest.raises(m.RecordError, match=message):
        m.RunRecord.from_dict(_patched(path, value))


def test_missing_required_field() -> None:
    data = _fixture("minimal-created.json")
    del data["project"]
    with pytest.raises(m.RecordError, match="project"):
        m.RunRecord.from_dict(data)


def test_unsupported_schema_version() -> None:
    data = _fixture("minimal-created.json")
    data["schema_version"] = "9.9"
    with pytest.raises(m.RecordError, match=r"unsupported schema_version '9\.9'"):
        m.RunRecord.from_dict(data)


def test_invalid_json() -> None:
    with pytest.raises(m.RecordError, match="invalid JSON"):
        m.RunRecord.from_json("{not json")


def test_encode_rejects_nonfinite_floats() -> None:
    record = _minimal()
    record.times.wall_s = math.nan
    with pytest.raises(m.RecordError, match="non-finite"):
        record.to_dict()
