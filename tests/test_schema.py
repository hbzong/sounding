# SPDX-License-Identifier: Apache-2.0
"""Tests for the public run-record schema (spec/run-record.schema.json)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "spec" / "run-record.schema.json"
FIXTURES = ROOT / "tests" / "fixtures" / "run-records"

SCHEMA: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)


def _def_validator(name: str) -> Draft202012Validator:
    """Validator for one of the schema's $defs (e.g. a metrics.jsonl line)."""
    sub = {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{name}"}
    return Draft202012Validator(sub)


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


def _errors(record: dict[str, Any]) -> list[str]:
    return [e.message for e in VALIDATOR.iter_errors(record)]


def test_schema_is_valid_json_schema() -> None:
    Draft202012Validator.check_schema(SCHEMA)


def test_schema_version_matches_id() -> None:
    version = SCHEMA["properties"]["schema_version"]["const"]
    assert SCHEMA["$id"].endswith(f"/{version}")


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.glob("*.json")))
def test_fixture_records_are_valid(name: str) -> None:
    assert _errors(_load(name)) == []


@pytest.mark.parametrize(
    ("filename", "definition"), [("metrics.jsonl", "metric"), ("events.jsonl", "event")]
)
def test_jsonl_fixture_lines_are_valid(filename: str, definition: str) -> None:
    validator = _def_validator(definition)
    lines = (FIXTURES / filename).read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        errors = [e.message for e in validator.iter_errors(json.loads(line))]
        assert errors == [], line


Mutation = Callable[[dict[str, Any]], None]


def _set(path: str, value: Any) -> Mutation:
    def apply(rec: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = rec
        for key in parents:
            node = node[int(key)] if key.isdigit() else node[key]
        node[int(last) if last.isdigit() else last] = value

    return apply


def _delete(path: str) -> Mutation:
    def apply(rec: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = rec
        for key in parents:
            node = node[int(key)] if key.isdigit() else node[key]
        del node[int(last) if last.isdigit() else last]

    return apply


INVALID: dict[str, Mutation] = {
    "wrong schema_version": _set("schema_version", "9.9"),
    "lowercase ulid": _set("run_id", "01jdq8a2b3c4d5e6f7g8h9j0km"),
    "ulid with excluded letter": _set("run_id", "01JDQ8A2B3C4D5E6F7G8H9J0KU"),
    "unknown top-level field": _set("ranking", 1),
    "unknown status": _set("status", "DONE"),
    "project with slash": _set("project", "a/b"),
    "timestamp without Z": _set("times.created", "2026-11-26T14:10:02"),
    "terminal status without ended": _delete("times.ended"),
    "relative input path": _set("inputs.0.path", "wc13_grd.nc"),
    "bad direction": _set("inputs.0.direction", "both"),
    "existing input without fingerprint": _delete("inputs.0.fingerprint"),
    "tier 1 without digest": _delete("inputs.0.fingerprint.digest"),
    "tier 1 without sampling": _delete("inputs.0.fingerprint.sampling"),
    "existing config without blob": _delete("config.files.0.blob"),
    "file config without path": _delete("config.files.0.path"),
    "blob not sha256": _set("config.files.0.blob", "md5:abc"),
    "metrics_ref escapes run dir": _set("metrics_ref", "../other/metrics.jsonl"),
    "metrics_ref absolute": _set("metrics_ref", "/tmp/metrics.jsonl"),
    "unknown lineage type": _set("lineage.0.type", "derived_from"),
    "lineage link with neither run_id nor path": _set("lineage.1", {"type": "member_of"}),
    "null used for unknown value": _set("name", None),
    "bbox latitude out of range": _set("facets.bbox.north", 95.0),
    "uppercase role": _set("inputs.0.role", "GRDNAME"),
    "grid without type": _set("facets.grids.0", {"dims": {"Lm": 54}}),
    "unknown grid type": _set("facets.grids.0.type", "spectral"),
    "zero time step": _set("facets.grids.0.dt_s", 0),
    "pattern on a plain file": _set("inputs.0.pattern", "*.nc"),
    "log ref escapes run dir": _set("logs.0.ref", "../stdout.log"),
    "old cpp_options name": _set("build.cpp_options", ["WC13"]),
}


@pytest.mark.parametrize("mutation", INVALID.values(), ids=INVALID.keys())
def test_invalid_records_are_rejected(mutation: Mutation) -> None:
    record = _load("roms-wc13-i4dvar-finished.json")
    mutation(record)
    assert _errors(record) != []


def test_running_requires_started() -> None:
    record = _load("minimal-created.json")
    record["status"] = "RUNNING"
    assert _errors(record) != []
    record["times"]["started"] = "2026-11-26T14:03:12Z"
    assert _errors(record) == []


def test_stdin_config_without_path_is_valid() -> None:
    record = _load("minimal-created.json")
    record["config"] = {
        "files": [
            {
                "role": "main",
                "source": "stdin",
                "active": True,
                "exists": True,
                "blob": "sha256:" + "0" * 64,
            }
        ]
    }
    assert _errors(record) == []


def test_fileset_requires_pattern_and_count() -> None:
    record = _load("schism-estuary-finished.json")
    del record["inputs"][2]["count"]
    assert _errors(record) != []
    record = _load("schism-estuary-finished.json")
    del record["outputs"][0]["pattern"]
    assert _errors(record) != []


def test_existing_config_needs_blob_or_fingerprint() -> None:
    record = _load("schism-estuary-finished.json")
    del record["config"]["files"][2]["fingerprint"]  # vgrid.in: no blob either
    assert _errors(record) != []


def test_metric_null_value_requires_nonfinite() -> None:
    validator = _def_validator("metric")
    line = {"name": "kinetic_enrg", "value": None, "time": "2026-11-26T14:20:13Z"}
    assert not validator.is_valid(line)
    assert validator.is_valid({**line, "nonfinite": "nan"})
