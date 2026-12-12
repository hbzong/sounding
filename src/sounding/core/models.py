# SPDX-License-Identifier: Apache-2.0
"""Dataclasses mirroring the run record (``spec/run-record.schema.json``).

The classes are plain data. Conversion to and from the JSON form is done by a small
codec driven by the type hints, so the field names and types here *are* the mapping:
a field named ``x`` is serialized as the JSON key ``x``. Conventions follow the spec:

- ``None`` means unknown and is omitted from the JSON (never written as ``null``).
- Timestamps are timezone-aware :class:`~datetime.datetime` objects, serialized as UTC
  ISO 8601 with a ``Z`` suffix. Naive datetimes are rejected.
- Model calendar times (``Facets.sim_start``/``sim_end``) stay strings, because model
  calendars need not be Gregorian.
- Absolute file paths are :class:`~pathlib.PurePosixPath`; ``ref`` fields keep the
  reference exactly as written in the config.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import re
import types
import typing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any, Literal, TypeVar, Union

SCHEMA_VERSION = "0.1"


class RecordError(ValueError):
    """A run record, metric or event could not be decoded."""


class Status(str, enum.Enum):
    """Run lifecycle state: ``CREATED -> RUNNING -> <terminal>``."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"
    BLOWUP = "BLOWUP"
    TIMEOUT = "TIMEOUT"
    KILLED = "KILLED"

    @property
    def is_terminal(self) -> bool:
        return self not in (Status.CREATED, Status.RUNNING)


ProducerMode = Literal["run", "ingest", "sdk"]
ConfigSource = Literal["file", "stdin"]
Direction = Literal["in", "out", "inout"]
RefSource = Literal["config", "log", "user"]
FileKind = Literal["file", "fileset"]
GridType = Literal["structured", "unstructured"]
BuildInfoSource = Literal["log", "build_dir", "executable", "user"]
FingerprintTier = Literal[0, 1, 2]
LineageType = Literal[
    "restart_from", "initialized_from", "nested_in", "coupled_with", "forced_by", "member_of"
]
ResolvedBy = Literal["fingerprint", "user"]
NonFinite = Literal["nan", "inf", "-inf"]


# --------------------------------------------------------------------------- records


@dataclass(kw_only=True)
class Producer:
    name: str
    version: str
    mode: ProducerMode | None = None


@dataclass(kw_only=True)
class ModelInfo:
    adapter: str
    adapter_version: str


@dataclass(kw_only=True)
class StatusDetail:
    message: str | None = None
    step: int | None = None
    model_time_s: float | None = None


@dataclass(kw_only=True)
class Times:
    created: datetime
    started: datetime | None = None
    ended: datetime | None = None
    wall_s: float | None = None


@dataclass(kw_only=True)
class BBox:
    west: float
    south: float
    east: float
    north: float


@dataclass(kw_only=True)
class GridFacet:
    """One computational grid.

    ``dims`` uses the model's own dimension names (ROMS ``Lm, Mm, N``; SCHISM ``nodes,
    elements, levels``; SWAN ``mxc, myc, mdc, msc``). ``n_horizontal`` and ``n_vertical``
    are the counts comparable across models. ``dt_s`` is omitted for stationary runs.
    """

    type: GridType
    name: str | None = None
    dims: dict[str, int] | None = None
    n_horizontal: int | None = None
    n_vertical: int | None = None
    dt_s: float | None = None


@dataclass(kw_only=True)
class Facets:
    """Cross-model summary. ``grids[i]`` is grid number ``i + 1``."""

    sim_start: str | None = None
    sim_end: str | None = None
    grids: list[GridFacet] | None = None
    bbox: BBox | None = None
    ntasks: int | None = None


@dataclass(kw_only=True)
class ConfigFile:
    role: str
    source: ConfigSource = "file"
    path: PurePosixPath | None = None
    ref: str | None = None
    parent: PurePosixPath | None = None
    active: bool = True
    exists: bool = True
    blob: str | None = None
    fingerprint: Fingerprint | None = None  # for files too large to store as a blob
    size: int | None = None
    adapter: str | None = None  # parser of this file, if not the run's main adapter


@dataclass(kw_only=True)
class Config:
    files: list[ConfigFile] = field(default_factory=list)
    parsed: dict[str, Any] | None = None


@dataclass(kw_only=True)
class Sampling:
    scheme: str
    head_bytes: int
    tail_bytes: int
    n_samples: int
    sample_bytes: int


@dataclass(kw_only=True)
class NetCDFInfo:
    format: str | None = None
    header_digest: str | None = None
    global_attributes: dict[str, str] | None = None


@dataclass(kw_only=True)
class Fingerprint:
    tier: FingerprintTier
    size: int
    mtime: datetime
    captured_at: datetime
    inode: int | None = None
    algorithm: str | None = None
    digest: str | None = None
    sampling: Sampling | None = None
    netcdf: NetCDFInfo | None = None


@dataclass(kw_only=True)
class FileRef:
    """A data file, or with ``kind="fileset"`` the files matching ``pattern`` under the
    directory ``path``. Data is referenced by fingerprint, never copied."""

    role: str
    path: PurePosixPath
    direction: Direction
    exists: bool
    kind: FileKind | None = None  # None means "file"
    pattern: str | None = None
    count: int | None = None
    ref: str | None = None
    grid: int | None = None
    source: RefSource | None = None
    fingerprint: Fingerprint | None = None


@dataclass(kw_only=True)
class Executable:
    path: PurePosixPath
    fingerprint: Fingerprint | None = None


@dataclass(kw_only=True)
class SourceInfo:
    version: str | None = None
    repository: str | None = None
    revision: str | None = None
    branch: str | None = None
    dirty: bool | None = None


@dataclass(kw_only=True)
class CompilerInfo:
    name: str | None = None
    version: str | None = None
    flags: str | None = None


@dataclass(kw_only=True)
class MPIInfo:
    implementation: str | None = None
    version: str | None = None


@dataclass(kw_only=True)
class BuildInfo:
    executable: Executable | None = None
    source: SourceInfo | None = None
    build_options: list[str] | None = None
    compiler: CompilerInfo | None = None
    mpi: MPIInfo | None = None
    info_source: BuildInfoSource | None = None
    extra: dict[str, Any] | None = None


@dataclass(kw_only=True)
class PlatformInfo:
    system: str | None = None
    release: str | None = None
    machine: str | None = None


@dataclass(kw_only=True)
class SchedulerInfo:
    type: str
    job_id: str | None = None
    array_task_id: str | None = None
    job_name: str | None = None
    partition: str | None = None
    nodes: int | None = None
    ntasks: int | None = None
    time_limit_s: float | None = None


@dataclass(kw_only=True)
class ContainerInfo:
    runtime: str | None = None
    image: str | None = None
    digest: str | None = None


@dataclass(kw_only=True)
class Execution:
    host: str | None = None
    user: str | None = None
    platform: PlatformInfo | None = None
    cwd: PurePosixPath | None = None
    command: list[str] | None = None
    stdin: PurePosixPath | None = None
    exit_code: int | None = None
    signal: str | None = None
    scheduler: SchedulerInfo | None = None
    env: dict[str, str] | None = None
    container: ContainerInfo | None = None


@dataclass(kw_only=True)
class LineageLink:
    """Link to another run. Unresolved links carry ``path`` but no ``run_id``."""

    type: LineageType
    run_id: str | None = None
    path: PurePosixPath | None = None
    resolved_by: ResolvedBy | None = None


@dataclass(kw_only=True)
class LogFile:
    """A saved model log: stdout/stderr, or a log file the model writes itself."""

    role: str
    ref: PurePosixPath
    source_path: PurePosixPath | None = None


@dataclass(kw_only=True)
class RunRecord:
    """The contents of ``run.json``."""

    run_id: str
    project: str
    model: ModelInfo
    producer: Producer
    times: Times
    status: Status = Status.CREATED
    schema_version: str = SCHEMA_VERSION
    name: str | None = None
    tags: dict[str, str] | None = None
    status_detail: StatusDetail | None = None
    facets: Facets | None = None
    config: Config | None = None
    build: BuildInfo | None = None
    inputs: list[FileRef] | None = None
    outputs: list[FileRef] | None = None
    execution: Execution | None = None
    lineage: list[LineageLink] | None = None
    metrics_ref: PurePosixPath | None = None
    events_ref: PurePosixPath | None = None
    logs: list[LogFile] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _encode_dataclass(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: Any) -> RunRecord:
        if isinstance(data, dict) and data.get("schema_version") != SCHEMA_VERSION:
            raise RecordError(
                f"unsupported schema_version {data.get('schema_version')!r} "
                f"(this version of sounding reads {SCHEMA_VERSION!r})"
            )
        return _decode_dataclass(cls, data, "")

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        return cls.from_dict(_loads(text))


# --------------------------------------------------------------- metrics and events


@dataclass(kw_only=True)
class Metric:
    """One line of ``metrics.jsonl``.

    A non-finite ``value`` (NaN, +/-inf, as printed by a blowing-up model) is stored as
    ``value=None`` with ``nonfinite`` set, because JSON has no NaN. Passing
    ``float("nan")`` does this automatically.
    """

    name: str
    value: float | None
    time: datetime | None = None  # stamped by the core when read live
    nonfinite: NonFinite | None = None
    step: int | None = None
    iteration: int | None = None
    model_time_s: float | None = None
    grid: int | None = None

    def __post_init__(self) -> None:
        if self.value is not None and not math.isfinite(self.value):
            if math.isnan(self.value):
                self.nonfinite = "nan"
            else:
                self.nonfinite = "inf" if self.value > 0 else "-inf"
            self.value = None
        if self.value is None and self.nonfinite is None:
            raise RecordError(f"metric {self.name!r}: value is None but nonfinite is not set")

    def to_dict(self) -> dict[str, Any]:
        return _encode_dataclass(self)

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Any) -> Metric:
        return _decode_dataclass(cls, data, "")

    @classmethod
    def from_json_line(cls, line: str) -> Metric:
        return cls.from_dict(_loads(line))


@dataclass(kw_only=True)
class Event:
    """One line of ``events.jsonl``.

    Types understood by the core: ``started``, ``finished``, ``blowup``, ``fatal``
    (unrecoverable model error, even with exit code 0), ``file_open``,
    ``file_create``, ``timing``, ``warning``, ``error``. Adapters may add namespaced
    types such as ``roms.something``.
    """

    type: str
    time: datetime | None = None  # stamped by the core when read live
    step: int | None = None
    model_time_s: float | None = None
    grid: int | None = None
    message: str | None = None
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _encode_dataclass(self)

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Any) -> Event:
        return _decode_dataclass(cls, data, "")

    @classmethod
    def from_json_line(cls, line: str) -> Event:
        return cls.from_dict(_loads(line))


def to_json_dict(obj: Any) -> dict[str, Any]:
    """Encode any record dataclass (e.g. ``Facets``, ``FileRef``) to its JSON form."""
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"expected a dataclass instance, got {type(obj).__name__}")
    return _encode_dataclass(obj)


# ---------------------------------------------------------------------- timestamps

_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})$"
)


def format_timestamp(value: datetime) -> str:
    """Serialize an aware datetime as UTC ISO 8601 with ``Z``, trimming zero fractions."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise RecordError(f"naive datetime not allowed: {value!r}")
    utc = value.astimezone(timezone.utc)
    text = utc.strftime("%Y-%m-%dT%H:%M:%S")
    if utc.microsecond:
        text += f".{utc.microsecond:06d}".rstrip("0")
    return text + "Z"


def parse_timestamp(text: str) -> datetime:
    """Parse an ISO 8601 timestamp with ``Z`` or an offset into an aware UTC datetime.

    Accepts 1-9 fractional digits (truncated to microseconds) on every supported Python.
    """
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise RecordError(f"invalid timestamp: {text!r}")
    year, month, day, hour, minute, second, frac, offset = match.groups()
    micro = int((frac or "0")[:6].ljust(6, "0"))
    if offset == "Z":
        tz = timezone.utc
    else:
        sign = 1 if offset[0] == "+" else -1
        tz = timezone(sign * timedelta(hours=int(offset[1:3]), minutes=int(offset[4:6])))
    try:
        parsed = datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), micro, tz
        )
    except ValueError as exc:
        raise RecordError(f"invalid timestamp: {text!r}: {exc}") from None
    return parsed.astimezone(timezone.utc)


# --------------------------------------------------------------------------- codec

T = TypeVar("T")
_NoneType = type(None)


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RecordError(f"invalid JSON: {exc}") from None


def _hints(cls: type) -> dict[str, Any]:
    hints = _HINT_CACHE.get(cls)
    if hints is None:
        hints = typing.get_type_hints(cls)
        _HINT_CACHE[cls] = hints
    return hints


_HINT_CACHE: dict[type, dict[str, Any]] = {}


def _is_required(f: dataclasses.Field[Any]) -> bool:
    return f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING


def _encode_dataclass(obj: Any) -> dict[str, Any]:
    """Encode a dataclass, omitting ``None`` except for required fields (e.g. Metric.value)."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if value is not None or _is_required(f):
            out[f.name] = _encode(value)
    return out


def _encode(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _encode_dataclass(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, datetime):
        return format_timestamp(value)
    if isinstance(value, PurePosixPath):
        return str(value)
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        raise RecordError(f"non-finite number cannot be stored in JSON: {value!r}")
    return value


def _decode_dataclass(cls: type[T], data: Any, where: str) -> T:
    if not isinstance(data, dict):
        raise RecordError(f"{where or '<root>'}: expected an object, got {type(data).__name__}")
    hints = _hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise RecordError(f"{where or '<root>'}: unknown field(s): {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, raw in data.items():
        # null is only meaningful for required-but-nullable fields such as Metric.value
        if raw is None and not _is_required(fields[name]):
            raise RecordError(f"{_join(where, name)}: null is not allowed (omit the field)")
        kwargs[name] = _decode(hints[name], raw, _join(where, name))
    try:
        return cls(**kwargs)
    except TypeError as exc:  # missing required fields
        raise RecordError(f"{where or '<root>'}: {exc}") from None


def _join(where: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{where}[{key}]"
    return f"{where}.{key}" if where else key


def _decode(tp: Any, raw: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if origin in (Union, types.UnionType):
        if raw is None and _NoneType in args:
            return None
        inner = [a for a in args if a is not _NoneType]
        if len(inner) != 1:
            raise TypeError(f"unsupported union type {tp!r}")
        return _decode(inner[0], raw, where)
    if tp is Any:
        return raw
    if origin is Literal:
        if not any(type(raw) is type(a) and raw == a for a in args):
            allowed = ", ".join(repr(a) for a in args)
            raise RecordError(f"{where}: expected one of {allowed}, got {raw!r}")
        return raw
    if origin is list:
        if not isinstance(raw, list):
            raise RecordError(f"{where}: expected an array, got {type(raw).__name__}")
        return [_decode(args[0], v, _join(where, i)) for i, v in enumerate(raw)]
    if origin is dict:
        if not isinstance(raw, dict):
            raise RecordError(f"{where}: expected an object, got {type(raw).__name__}")
        return {k: _decode(args[1], v, _join(where, k)) for k, v in raw.items()}
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return _decode_dataclass(tp, raw, where)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        try:
            return tp(raw)
        except ValueError:
            allowed = ", ".join(repr(m.value) for m in tp)
            raise RecordError(f"{where}: expected one of {allowed}, got {raw!r}") from None
    if tp is datetime:
        if not isinstance(raw, str):
            raise RecordError(f"{where}: expected a timestamp string")
        try:
            return parse_timestamp(raw)
        except RecordError as exc:
            raise RecordError(f"{where}: {exc}") from None
    if tp is PurePosixPath:
        if not isinstance(raw, str) or not raw:
            raise RecordError(f"{where}: expected a path string")
        return PurePosixPath(raw)
    if tp is bool:
        if not isinstance(raw, bool):
            raise RecordError(f"{where}: expected a boolean, got {raw!r}")
        return raw
    if tp is int:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise RecordError(f"{where}: expected an integer, got {raw!r}")
        return raw
    if tp is float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RecordError(f"{where}: expected a number, got {raw!r}")
        return float(raw)
    if tp is str:
        if not isinstance(raw, str):
            raise RecordError(f"{where}: expected a string, got {raw!r}")
        return raw
    raise TypeError(f"unsupported field type {tp!r} at {where}")
