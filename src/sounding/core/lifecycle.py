# SPDX-License-Identifier: Apache-2.0
"""The run lifecycle behind ``sounding run``.

Guarantee (design principle 7): a failure inside sounding never kills, blocks or changes
the exit code of the wrapped command. Every sounding step goes through :class:`_Guard`,
which turns exceptions into warnings; the command is launched even if everything before
it failed.

The wrapped command inherits stdin, stdout and stderr directly, so its output, buffering
and terminal behavior are exactly as without sounding.
"""

from __future__ import annotations

import contextlib
import getpass
import logging
import os
import platform
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import FrameType
from typing import Any, TypeVar

from sounding import __version__
from sounding.adapters.base import (
    LineageHint,
    LogSource,
    ModelAdapter,
    ParsedConfig,
    RunContext,
    RunOutcome,
)
from sounding.adapters.generic import GenericAdapter
from sounding.core.fingerprint import fingerprint_file, fingerprint_fileset, utc_now
from sounding.core.heartbeat import Heartbeat
from sounding.core.ids import new_ulid
from sounding.core.lineage import PendingLink, resolve
from sounding.core.logfollow import FileFollower, LineFeeder, StreamTee, compress_log, open_log
from sounding.core.models import (
    BuildInfo,
    Config,
    ConfigFile,
    ContainerInfo,
    Event,
    Execution,
    FileRef,
    Fingerprint,
    FingerprintTier,
    LineageLink,
    LogFile,
    Metric,
    ModelInfo,
    PlatformInfo,
    Producer,
    ProducerMode,
    RunRecord,
    SchedulerInfo,
    Status,
    StatusDetail,
    Times,
)
from sounding.core.registry import select_adapter
from sounding.store.base import Store

log = logging.getLogger("sounding.lifecycle")

T = TypeVar("T")

#: Config files larger than this are fingerprinted instead of stored as blobs.
CONFIG_BLOB_MAX_BYTES = 4 * 1024 * 1024

#: How long to wait for output streams to close after the child exits (a background
#: process started by the model may keep them open).
STREAM_CLOSE_TIMEOUT_S = 10.0

#: Signals forwarded to the child. SIGINT/SIGQUIT are not forwarded: a terminal sends
#: them to the whole foreground process group, so the child already receives them.
FORWARDED_SIGNALS = ("SIGTERM", "SIGHUP", "SIGUSR1", "SIGUSR2")

#: Environment variables recorded. Never the full environment: it may hold secrets.
ENV_PREFIXES = (
    "SLURM_",
    "PBS_",
    "LSB_",
    "OMP_",
    "MKL_",
    "I_MPI_",
    "OMPI_MCA_",
    "MPICH_",
    "FI_",
    "UCX_",
)
ENV_NAMES = frozenset({"LOADEDMODULES", "MODULESHOME", "LMOD_SYSTEM_NAME", "CONDA_DEFAULT_ENV"})
#: Variables matching the prefixes above that are dropped anyway.
ENV_DENY_SUBSTRINGS = ("TOKEN", "SECRET", "PASSWORD", "CRED", "KEY")


@dataclass
class RunResult:
    """How the wrapped command ended. ``signal`` is set if it was killed by one."""

    exit_code: int
    signal: int | None = None
    record: RunRecord | None = None


@dataclass
class _Guard:
    """Runs sounding steps; any exception becomes one warning and a default value."""

    failures: list[str] = field(default_factory=list)

    def __call__(self, label: str, fn: Callable[..., T], *args: Any, default: T) -> T:
        try:
            return fn(*args)
        except Exception as exc:
            self.failures.append(label)
            log.warning("%s failed: %s: %s", label, type(exc).__name__, exc)
            log.debug("traceback for %s", label, exc_info=True)
            return default


# ------------------------------------------------------------------- environment


def capture_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Whitelisted environment variables (see ``ENV_PREFIXES`` and ``ENV_NAMES``)."""
    return {
        k: v
        for k, v in sorted(environ.items())
        if (k in ENV_NAMES or k.startswith(ENV_PREFIXES))
        and not any(bad in k.upper() for bad in ENV_DENY_SUBSTRINGS)
    }


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def scheduler_info(environ: Mapping[str, str]) -> SchedulerInfo | None:
    if "SLURM_JOB_ID" in environ:
        return SchedulerInfo(
            type="slurm",
            job_id=environ["SLURM_JOB_ID"],
            array_task_id=environ.get("SLURM_ARRAY_TASK_ID"),
            job_name=environ.get("SLURM_JOB_NAME"),
            partition=environ.get("SLURM_JOB_PARTITION"),
            nodes=_int(environ.get("SLURM_JOB_NUM_NODES")),
            ntasks=_int(environ.get("SLURM_NTASKS")),
        )
    if "PBS_JOBID" in environ:
        return SchedulerInfo(
            type="pbs",
            job_id=environ["PBS_JOBID"],
            array_task_id=environ.get("PBS_ARRAY_INDEX"),
            job_name=environ.get("PBS_JOBNAME"),
            partition=environ.get("PBS_QUEUE"),
        )
    if "LSB_JOBID" in environ:
        return SchedulerInfo(
            type="lsf",
            job_id=environ["LSB_JOBID"],
            array_task_id=environ.get("LSB_JOBINDEX"),
            job_name=environ.get("LSB_JOBNAME"),
            partition=environ.get("LSB_QUEUE"),
        )
    return None


def container_info(environ: Mapping[str, str]) -> ContainerInfo | None:
    for runtime, var in (
        ("apptainer", "APPTAINER_CONTAINER"),
        ("singularity", "SINGULARITY_CONTAINER"),
    ):
        if var in environ:
            return ContainerInfo(runtime=runtime, image=environ[var])
    return None


def stdin_source() -> Path | None:
    """Path of the file redirected to stdin (``model < ocean.in``), if determinable."""
    try:
        if not stat.S_ISREG(os.fstat(0).st_mode):
            return None
    except OSError:
        return None
    candidates: list[str] = []
    if sys.platform.startswith("linux"):
        candidates.append(str(Path("/proc/self/fd/0").readlink()))
    elif sys.platform == "darwin":
        import fcntl

        raw = fcntl.fcntl(0, fcntl.F_GETPATH, b"\0" * 1024)  # type: ignore[attr-defined,unused-ignore]
        candidates.append(raw.split(b"\0", 1)[0].decode())
    for candidate in candidates:
        path = Path(candidate)
        if path.is_absolute() and path.is_file():
            return path
    return None


# ------------------------------------------------------------------------ status


def decide_status(
    *,
    exit_code: int | None,
    child_signal: int | None,
    received_signals: Sequence[int],
    under_scheduler: bool,
    events: Sequence[Event],
) -> tuple[Status, StatusDetail | None]:
    """The final status of a run. Model-reported events win over the exit code, because
    some models exit 0 after an error (SWAN) or non-zero after a handled blow-up."""
    for event in events:
        if event.type == "blowup":
            return Status.BLOWUP, StatusDetail(
                message=event.message, step=event.step, model_time_s=event.model_time_s
            )
    for event in events:
        if event.type == "fatal":
            return Status.FAILED, StatusDetail(
                message=event.message, step=event.step, model_time_s=event.model_time_s
            )
    if under_scheduler and signal.SIGTERM in received_signals:
        # Slurm/PBS send SIGTERM at the time limit (and on scancel; indistinguishable here).
        return Status.TIMEOUT, StatusDetail(message="SIGTERM from the batch scheduler")
    if child_signal is not None:
        return Status.KILLED, StatusDetail(message=f"killed by {signal.Signals(child_signal).name}")
    if received_signals:
        name = signal.Signals(received_signals[0]).name
        if exit_code != 0:
            return Status.KILLED, StatusDetail(message=f"stopped after {name}")
    if exit_code is None:  # ingest without a known exit code: only the logs can tell
        if any(event.type == "finished" for event in events):
            return Status.FINISHED, None
        return Status.FAILED, StatusDetail(
            message="exit code unknown and the logs show no normal end"
        )
    if exit_code == 0:
        return Status.FINISHED, None
    return Status.FAILED, StatusDetail(message=f"exit code {exit_code}")


# ---------------------------------------------------------------- parsed records


class _RecordSink:
    """Appends parsed metrics and events to the run directory, from any thread.

    Keeps the events in memory (they go to ``post_run``) and the last step and model
    time seen (for the heartbeat).
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events: list[Event] = []
        self.wrote: set[str] = set()
        self.step: int | None = None
        self.model_time_s: float | None = None
        self._lock = threading.Lock()
        self._files: dict[str, Any] = {}
        self._failed: set[str] = set()

    def emit(self, records: Sequence[Metric | Event]) -> None:
        with self._lock:
            for name, items in (
                ("metrics.jsonl", [r for r in records if isinstance(r, Metric)]),
                ("events.jsonl", [r for r in records if isinstance(r, Event)]),
            ):
                if items:
                    self._write(name, items)
            for r in records:
                if isinstance(r, Event):
                    self.events.append(r)
                elif r.step is not None:
                    self.step = r.step
                    if r.model_time_s is not None:
                        self.model_time_s = r.model_time_s

    def _write(self, name: str, items: Sequence[Metric | Event]) -> None:
        if name in self._failed:
            return
        lines = []
        for item in items:
            try:
                lines.append(item.to_json_line() + "\n")
            except Exception as exc:  # e.g. an adapter put non-JSON data in an event
                log.warning("dropping unencodable %s: %s", type(item).__name__, exc)
        try:
            fh = self._files.get(name)
            if fh is None:
                fh = self._files[name] = (self.run_dir / name).open("a", encoding="utf-8")
            fh.writelines(lines)
            fh.flush()
            self.wrote.add(name)
        except OSError as exc:
            self._failed.add(name)
            log.warning("cannot write %s (%s); parsed records are incomplete", name, exc)

    def close(self) -> None:
        with self._lock:
            for fh in self._files.values():
                with contextlib.suppress(OSError):
                    fh.close()
            self._files.clear()


# ---------------------------------------------------------------------- the run


class _Run:
    def __init__(
        self,
        cmd: Sequence[str],
        *,
        store: Store | None,
        project: str,
        name: str | None,
        tags: Mapping[str, str] | None,
        adapters: Sequence[ModelAdapter],
        adapter_name: str | None,
        cwd: Path,
        environ: Mapping[str, str],
        fingerprint_tier: FingerprintTier = 1,
        mode: ProducerMode = "run",
        stdin: Path | None = None,
    ) -> None:
        self.cmd = list(cmd)
        self.mode = mode
        self.tier = fingerprint_tier
        self.store = store
        self.cwd = cwd
        self.environ = environ
        self.guard = _Guard()
        self.received: list[int] = []
        self.child: subprocess.Popen[bytes] | None = None
        self._store_ok = store is not None
        self._saving = False
        self._provisional_pending = False

        if mode == "run":
            source = self.guard("stdin detection", stdin_source, default=None)
        else:
            source = stdin
        self.ctx = RunContext(cmd=tuple(cmd), cwd=cwd, stdin=source, stdin_source=source, mode=mode)
        fallback: ModelAdapter = GenericAdapter()
        self.adapter = self.guard(
            "adapter selection", select_adapter, self.ctx, adapters, adapter_name, default=fallback
        )
        now = utc_now()
        self.record = RunRecord(
            run_id=new_ulid(now),
            project=project,
            name=name,
            tags=dict(tags) if tags else None,
            model=ModelInfo(adapter=self.adapter.name, adapter_version=str(self.adapter.version)),
            producer=Producer(name="sounding", version=__version__, mode=mode),
            times=Times(created=now),
        )
        self.cfg: ParsedConfig | None = None
        self.log_sources: list[LogSource] = []
        self.tees: dict[str, StreamTee] = {}  # kind -> tee, for stdout/stderr sources
        self.followers: dict[str, FileFollower] = {}  # role -> follower, for file sources
        self.sink: _RecordSink | None = None
        self.captured: set[str] = set()  # stdout/stderr kinds with a raw log in run_dir
        self.pending_links: list[PendingLink] = []
        self.heartbeat: Heartbeat | None = None
        self.run_dir: Path | None = None

    # -- helpers ------------------------------------------------------------

    def _abs(self, path: PurePosixPath) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.cwd / p

    def _save(self, label: str) -> None:
        if self.store is None or not self._store_ok:
            return
        self._saving = True
        try:
            self.store.write_run(self.record)
        except Exception as exc:
            # Warn once; keep running the model without recording.
            self._store_ok = False
            log.warning(
                "cannot write the run record (%s: %s); the command runs unrecorded",
                type(exc).__name__,
                exc,
            )
            log.debug("traceback for %s", label, exc_info=True)
        finally:
            self._saving = False
        if self._provisional_pending:
            self._provisional_pending = False
            self._provisional_timeout()

    def _snapshot_config(self, f: ConfigFile) -> ConfigFile:
        path = self.ctx.stdin if f.source == "stdin" else (self._abs(f.path) if f.path else None)
        if path is None or not path.is_file():
            f.exists = False
            if f.active:
                log.warning("config file %s (%s) not found", f.path or "<stdin>", f.role)
            return f
        f.exists = True
        f.size = path.stat().st_size
        if self.store is not None and f.size <= CONFIG_BLOB_MAX_BYTES:
            f.blob = self.guard(
                f"storing config {path}", self.store.put_blob, path.read_bytes(), default=None
            )
        if f.blob is None:
            f.fingerprint = fingerprint_file(path, self.tier)
        return f

    def _fill_ref(self, ref: FileRef) -> FileRef:
        path = self._abs(ref.path)
        ref.path = PurePosixPath(path)
        if ref.kind == "fileset" and ref.pattern:
            fp, count = fingerprint_fileset(path, ref.pattern, self.tier)
            ref.count = count
        else:
            fp = fingerprint_file(path, self.tier)
        ref.fingerprint = fp
        ref.exists = fp is not None
        return ref

    def _fill_refs(self, label: str, refs: Sequence[FileRef]) -> list[FileRef]:
        out = []
        for ref in refs:
            filled = self.guard(
                f"fingerprinting {label} {ref.path}", self._fill_ref, ref, default=None
            )
            if filled is None:  # could not stat: record without fingerprint
                ref.fingerprint, ref.count, ref.exists = None, None, False
                filled = ref
            out.append(filled)
        return out

    def _refine_inputs(self, refs: Sequence[FileRef]) -> list[FileRef]:
        """Keep pre-run fingerprints of inputs that stay; fingerprint new ones."""
        before = {(r.role, str(r.path)): r for r in self.record.inputs or []}
        kept = [before.get((r.role, str(self._abs(r.path)))) for r in refs]
        new = [r for r, k in zip(refs, kept, strict=True) if k is None]
        filled = iter(self._fill_refs("input", new))
        return [k if k is not None else next(filled) for k in kept]

    def _fill_build(self, build: BuildInfo) -> BuildInfo:
        if build.executable is not None:
            exe = build.executable
            exe.fingerprint = self.guard(
                "fingerprinting executable",
                fingerprint_file,
                self._abs(exe.path),
                self.tier,
                default=None,
            )
        return build

    # -- phases -------------------------------------------------------------

    def prepare(self) -> None:
        g, a, ctx = self.guard, self.adapter, self.ctx
        no_files: list[ConfigFile] = []
        files = g("discover_config", a.discover_config, ctx, default=no_files)
        files = [g("config snapshot", self._snapshot_config, f, default=f) for f in files]
        self.cfg = g("parse_config", a.parse_config, ctx, files, default=None)
        cfg = self.cfg or ParsedConfig(context=ctx, files=files)
        self.record.config = (
            Config(files=cfg.files, parsed=cfg.parsed or None) if cfg.files else None
        )
        self.record.facets = cfg.facets if cfg.facets != type(cfg.facets)() else None
        self.record.inputs = (
            self._fill_refs("input", g("discover_inputs", a.discover_inputs, cfg, default=[]))
            or None
        )
        build = g("build_info", a.build_info, cfg, default=None)
        self.record.build = self._fill_build(build) if build is not None else None
        self.record.execution = g("execution info", self._execution, default=None)
        no_sources: list[LogSource] = []
        self.log_sources = g("log_sources", a.log_sources, cfg, default=no_sources)
        g("lineage hints", self._lineage_hints, cfg, default=None)
        self._save("record (CREATED)")

    def _lineage_hints(self, cfg: ParsedConfig) -> None:
        """Fingerprint each hinted file (or file set) now: the model may overwrite it."""
        known = {
            (str(r.path), r.pattern if r.kind == "fileset" else None): r.fingerprint
            for r in self.record.inputs or []
        }
        no_hints: list[LineageHint] = []
        hints = self.guard("lineage_hints", self.adapter.lineage_hints, cfg, default=no_hints)
        for hint in hints:
            path = self._abs(PurePosixPath(hint.path))
            fp = known.get((str(path), hint.pattern))
            if fp is None and hint.pattern:
                no_set: tuple[Fingerprint | None, int] = (None, 0)
                fp, _ = self.guard(
                    f"fingerprinting {path}/{hint.pattern}",
                    fingerprint_fileset,
                    path,
                    hint.pattern,
                    self.tier,
                    default=no_set,
                )
            elif fp is None:
                fp = self.guard(
                    f"fingerprinting {path}", fingerprint_file, path, self.tier, default=None
                )
            if fp is None:
                log.debug("lineage hint %s: %s does not exist; ignored", hint.type, path)
                continue
            self.pending_links.append(
                PendingLink(
                    type=hint.type,
                    path=PurePosixPath(path),
                    fingerprint=fp,
                    role=hint.role,
                    pattern=hint.pattern,
                )
            )
        self.record.lineage = [
            LineageLink(type=p.type, path=p.link_path) for p in self.pending_links
        ] or None

    def _resolve_lineage(self, dropped_inputs: set[tuple[str, str]]) -> None:
        # A hint about an input that post_run decided the model did not read (e.g. ROMS
        # ini file under ANA_INITIAL) is no lineage.
        self.pending_links = [
            p for p in self.pending_links if (p.role or "", str(p.path)) not in dropped_inputs
        ]
        if not self.pending_links:
            self.record.lineage = None
            return
        runs = self.store.iter_runs() if self.store is not None and self._store_ok else iter(())
        self.record.lineage = (
            resolve(
                self.pending_links,
                runs,
                this_run_id=self.record.run_id,
                created=self.record.times.created,
            )
            or None
        )

    def _execution(self) -> Execution:
        if self.mode != "run":  # the host, user and environment of now are not the run's
            return Execution(
                cwd=PurePosixPath(self.cwd),
                command=self.cmd or None,
                stdin=PurePosixPath(self.ctx.stdin_source) if self.ctx.stdin_source else None,
            )

        def safe(fn: Callable[[], str]) -> str | None:
            try:
                return fn()
            except Exception:
                return None

        uname = platform.uname()
        return Execution(
            host=safe(socket.gethostname),
            user=safe(getpass.getuser),
            platform=PlatformInfo(
                system=uname.system, release=uname.release, machine=uname.machine
            ),
            cwd=PurePosixPath(self.cwd),
            command=self.cmd,
            stdin=PurePosixPath(self.ctx.stdin_source) if self.ctx.stdin_source else None,
            scheduler=scheduler_info(self.environ),
            env=capture_env(self.environ) or None,
            container=container_info(self.environ),
        )

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        self.received.append(signum)
        if self.child is not None and self.child.poll() is None:
            with contextlib.suppress(OSError):
                self.child.send_signal(signum)
            if signum == signal.SIGTERM and self._under_scheduler():
                self._provisional_timeout()

    def _under_scheduler(self) -> bool:
        ex = self.record.execution
        return ex is not None and ex.scheduler is not None

    def _provisional_timeout(self) -> None:
        """Record TIMEOUT right away when the scheduler sends SIGTERM.

        At a time limit Slurm signals every process of the job, including the batch
        shell; when that shell exits, the remaining processes (us) may be killed before
        the normal post-run capture. The final record overwrites this one if we live.
        """
        if self._saving:  # interrupted a write: redo after it (see _save)
            self._provisional_pending = True
            return
        try:
            status, detail = decide_status(
                exit_code=None,
                child_signal=None,
                received_signals=[signal.SIGTERM],
                under_scheduler=True,
                events=[],
            )
            self.record.status, self.record.status_detail = status, detail
            self.record.times.ended = utc_now()
            if self.run_dir is not None:
                self.record.logs = [
                    LogFile(role=kind, ref=PurePosixPath(f"{kind}.log")) for kind in self.tees
                ] or None
            self._save("record (provisional TIMEOUT)")
        except Exception:  # never raise from a signal handler
            log.debug("provisional TIMEOUT record failed", exc_info=True)

    def execute(self) -> RunResult:
        previous: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():  # signal() needs it
            for name in FORWARDED_SIGNALS:
                sig = getattr(signal, name, None)
                if sig is not None:
                    previous[sig] = signal.signal(sig, self._on_signal)
        started = time.monotonic()
        try:
            self.guard("output capture setup", self._setup_capture, default=None)
            stdout_tee = self.tees.get("stdout")
            stderr_tee = self.tees.get("stderr")
            try:
                self.child = subprocess.Popen(
                    self.cmd,
                    cwd=self.cwd,
                    stdout=stdout_tee.child_fd if stdout_tee else None,
                    stderr=stderr_tee.child_fd if stderr_tee else None,
                )
            except OSError as exc:
                for tee in self.tees.values():
                    tee.abort()
                self.tees.clear()
                return self._launch_failed(exc)
            for tee in self.tees.values():
                tee.start()
            for follower in self.followers.values():
                follower.start()
            # Deliver signals that arrived before the child existed.
            for signum in self.received:
                self._on_signal(signum, None)
            self.record.status = Status.RUNNING
            self.record.times.started = utc_now()
            self._save("record (RUNNING)")
            self.guard("heartbeat", self._start_heartbeat, default=None)
            returncode = self.child.wait()
            for kind, tee in self.tees.items():
                if not tee.join(STREAM_CLOSE_TIMEOUT_S):
                    log.warning(
                        "%s is still held open by a background process; its log may be incomplete",
                        kind,
                    )
            for follower in self.followers.values():
                follower.stop(STREAM_CLOSE_TIMEOUT_S)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        self.record.times.wall_s = round(time.monotonic() - started, 3)
        exit_code = returncode if returncode >= 0 else None
        child_signal = -returncode if returncode < 0 else None
        self.guard("post-run capture", self.finish, exit_code, child_signal, default=None)
        return RunResult(
            exit_code=returncode if returncode >= 0 else 128 + (child_signal or 0),
            signal=child_signal,
            record=self.record,
        )

    # -- logs -------------------------------------------------------------

    def _ensure_run_dir(self) -> Path | None:
        if self.run_dir is None and self.store is not None and self._store_ok:
            run_dir = self.store.run_dir(self.record.project, self.record.run_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            self.run_dir = run_dir
        return self.run_dir

    def _feeder(self, source: LogSource) -> LineFeeder | None:
        if self.cfg is None or self.sink is None:
            return None
        parser = self.guard(
            f"log_parser({source.role})", self.adapter.log_parser, self.cfg, source, default=None
        )
        if parser is None:
            return None
        return LineFeeder(parser, source.role, self.sink.emit, stamp=self.mode == "run")

    def _setup_capture(self) -> None:
        """Tee stdout/stderr into the run directory and follow model-written logs; the
        adapter's parsers read both as the model writes them."""
        if not self.log_sources:
            return
        run_dir = self._ensure_run_dir()
        if run_dir is None:
            return
        self.sink = _RecordSink(run_dir)
        dest = {"stdout": sys.stdout.fileno(), "stderr": sys.stderr.fileno()}
        for source in self.log_sources:
            if source.kind in dest and source.kind not in self.tees:
                feeder = self._feeder(source)
                self.tees[source.kind] = StreamTee(
                    dest[source.kind], run_dir / f"{source.kind}.log", feeder
                )
                self.captured.add(source.kind)
            elif source.kind == "file" and source.path is not None:
                feeder = self._feeder(source)
                if feeder is not None and source.role not in self.followers:
                    path = self._abs(PurePosixPath(source.path))
                    final = self._final_path(source)
                    self.followers[source.role] = FileFollower(path, feeder, final=final)

    def _final_path(self, source: LogSource) -> Path | None:
        if source.final_path is None:
            return None
        return self._abs(PurePosixPath(source.final_path))

    def _start_heartbeat(self) -> None:
        run_dir = self._ensure_run_dir()
        if run_dir is None:
            return
        sink = self.sink

        def info() -> dict[str, Any]:
            if sink is None:
                return {}
            return {"step": sink.step, "model_time_s": sink.model_time_s}

        self.heartbeat = Heartbeat(run_dir, info)
        self.heartbeat.start()

    def _save_logs(self) -> None:
        """Compress the captured logs (and copies of model-written logs) into the run
        directory. They were parsed live."""
        if self.sink is not None:
            self.sink.close()
            for name in self.sink.wrote:
                if name == "metrics.jsonl":
                    self.record.metrics_ref = PurePosixPath(name)
                else:
                    self.record.events_ref = PurePosixPath(name)
        if self.run_dir is None:
            return
        saved: list[LogFile] = []
        for source in self.log_sources:
            if source.kind == "file" and source.path is not None:
                path = self._abs(PurePosixPath(source.path))
                raw_in_run_dir = False
                follower = self.followers.get(source.role)
                if follower is not None and not follower.seen:
                    continue  # not written during this run (maybe a leftover)
                final = self._final_path(source)
                if final is not None and not path.is_file():
                    path = final  # renamed when the model exited
            elif source.kind in self.captured:
                path = self.run_dir / f"{source.kind}.log"
                raw_in_run_dir = True
            else:
                continue
            if not path.is_file() or path.stat().st_size == 0:
                if raw_in_run_dir:
                    path.unlink(missing_ok=True)
                continue
            base = (
                (self.run_dir / source.role)
                if raw_in_run_dir
                else (self.run_dir / "logs" / source.role)
            )
            stored = self.guard(
                f"saving log {source.role}",
                compress_log,
                path,
                base.with_name(base.name + ".log"),
                default=None,
            )
            if stored is not None:
                saved.append(
                    LogFile(
                        role=source.role,
                        ref=PurePosixPath(stored.relative_to(self.run_dir).as_posix()),
                        source_path=None if raw_in_run_dir else PurePosixPath(path),
                    )
                )
                if raw_in_run_dir:
                    path.unlink(missing_ok=True)
        self.record.logs = saved or None

    def _append_records(self, records: Sequence[Metric | Event]) -> None:
        """Records produced after the logs closed (``post_run`` events)."""
        if not records or self._ensure_run_dir() is None or self.run_dir is None:
            return
        sink = _RecordSink(self.run_dir)
        sink.emit(records)
        sink.close()
        if "events.jsonl" in sink.wrote:
            self.record.events_ref = PurePosixPath("events.jsonl")
        if "metrics.jsonl" in sink.wrote:
            self.record.metrics_ref = PurePosixPath("metrics.jsonl")

    def _launch_failed(self, exc: OSError) -> RunResult:
        code = 127 if isinstance(exc, FileNotFoundError) else 126
        reason = "command not found" if code == 127 else (exc.strerror or str(exc))
        log.error("%s: %s", self.cmd[0], reason)
        self.record.status = Status.FAILED
        self.record.status_detail = StatusDetail(message=f"{self.cmd[0]}: {reason}")
        self.record.times.ended = utc_now()
        if self.record.execution is not None:
            self.record.execution.exit_code = code
        self._save("record (FAILED)")
        return RunResult(exit_code=code, record=self.record)

    def finish(self, exit_code: int | None, child_signal: int | None) -> None:
        g, a = self.guard, self.adapter
        ex = self.record.execution
        if ex is not None:
            ex.exit_code = exit_code
            ex.signal = signal.Signals(child_signal).name if child_signal else None
        if self.heartbeat is not None:
            g("stopping heartbeat", self.heartbeat.stop, default=None)
        g("saving logs", self._save_logs, default=None)
        log_events = list(self.sink.events) if self.sink is not None else []
        outcome = RunOutcome(
            exit_code=exit_code,
            signal=signal.Signals(child_signal).name if child_signal else None,
            events=tuple(log_events),
        )
        report = g("post_run", a.post_run, self.cfg, outcome, default=None) if self.cfg else None
        dropped_inputs: set[tuple[str, str]] = set()
        events: list[Event] = list(log_events)
        if report is not None:
            self.record.outputs = self._fill_refs("output", report.outputs) or None
            events += list(report.events)
            g("writing post-run events", self._append_records, list(report.events), default=None)
            if report.build is not None:
                self.record.build = self._fill_build(report.build)
            if report.config_files is not None and self.record.config is not None:
                self.record.config.files = report.config_files
            if report.facets is not None:
                self.record.facets = report.facets
            if report.inputs is not None:
                before = {(r.role, str(r.path)) for r in self.record.inputs or []}
                self.record.inputs = self._refine_inputs(report.inputs) or None
                after = {(r.role, str(r.path)) for r in self.record.inputs or []}
                dropped_inputs = before - after
        self.record.status, self.record.status_detail = decide_status(
            exit_code=exit_code,
            child_signal=child_signal,
            received_signals=self.received,
            under_scheduler=ex is not None and ex.scheduler is not None,
            events=events,
        )
        g("lineage resolution", self._resolve_lineage, dropped_inputs, default=None)
        if self.mode == "run":
            self.record.times.ended = utc_now()
        self._save("record (final)")

    def ingest(self, logs: Mapping[str, Path], exit_code: int | None) -> None:
        """Record a run that already happened: replay its saved logs, then post-run."""
        run_dir = self._ensure_run_dir()
        if run_dir is None:
            raise OSError("cannot write to the store")
        self.sink = _RecordSink(run_dir)
        declared = {s.kind for s in self.log_sources}
        for kind in sorted(set(logs) - declared):
            log.warning(
                "the %s adapter does not read %s; saved without parsing", self.adapter.name, kind
            )
        latest: float | None = None
        for source in self.log_sources:
            if source.kind in ("stdout", "stderr"):
                given = logs.get(source.kind)
                if given is None:
                    continue
                path = run_dir / f"{source.kind}.log"
                with open_log(given) as fin, path.open("wb") as fout:
                    while chunk := fin.read(1 << 16):
                        fout.write(chunk)
                self.captured.add(source.kind)
                mtime = given.stat().st_mtime
            elif source.kind == "file" and source.path is not None:
                path = self._abs(PurePosixPath(source.path))
                final = self._final_path(source)
                if final is not None and not path.is_file():
                    path = final
                if not path.is_file():
                    continue
                mtime = path.stat().st_mtime
            else:
                continue
            latest = mtime if latest is None else max(latest, mtime)
            feeder = self._feeder(source)
            if feeder is not None:
                with path.open("rb") as fh:
                    while chunk := fh.read(1 << 16):
                        feeder.feed_bytes(chunk)
                feeder.close()
        if latest is not None:  # the last time the model wrote a log: when it ended
            self.record.times.ended = datetime.fromtimestamp(latest, timezone.utc)
        self.finish(exit_code, None)


def run(
    cmd: Sequence[str],
    *,
    store: Store | None,
    project: str,
    adapters: Sequence[ModelAdapter],
    name: str | None = None,
    tags: Mapping[str, str] | None = None,
    adapter_name: str | None = None,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
    fingerprint_tier: FingerprintTier = 1,
) -> RunResult:
    """Record and run ``cmd``. Returns how the command ended; never raises for sounding
    failures (only for an empty command)."""
    if not cmd:
        raise ValueError("no command to run")
    try:
        session = _Run(
            cmd,
            store=store,
            project=project,
            name=name,
            tags=tags,
            adapters=adapters,
            adapter_name=adapter_name,
            cwd=cwd or Path.cwd(),
            environ=os.environ if environ is None else environ,
            fingerprint_tier=fingerprint_tier,
        )
    except Exception as exc:
        log.warning(
            "cannot record this run (%s: %s); running it unrecorded", type(exc).__name__, exc
        )
        return _run_unrecorded(cmd, cwd)
    session.guard("pre-run capture", session.prepare, default=None)
    return session.execute()


class IngestError(Exception):
    """The run could not be recorded."""


def ingest(
    directory: Path,
    *,
    store: Store,
    project: str,
    adapters: Sequence[ModelAdapter],
    cmd: Sequence[str] = (),
    stdin: Path | None = None,
    logs: Mapping[str, Path] | None = None,
    exit_code: int | None = None,
    name: str | None = None,
    tags: Mapping[str, str] | None = None,
    adapter_name: str | None = None,
    fingerprint_tier: FingerprintTier = 1,
) -> RunRecord:
    """Record a run that happened without sounding, from its directory and saved logs.

    ``cmd`` is how the model was launched, if known (adapters use it to find the
    config); ``stdin`` the file it read on standard input; ``logs`` maps ``stdout`` /
    ``stderr`` to saved copies (plain, ``.gz`` or ``.zst``). Log files the model writes
    itself are found by the adapter. Without ``exit_code`` the status comes from the
    logs alone. Unlike ``run``, failures raise :class:`IngestError`: no model is at stake.
    """
    session = _Run(
        cmd,
        store=store,
        project=project,
        name=name,
        tags=tags,
        adapters=adapters,
        adapter_name=adapter_name,
        cwd=directory.resolve(),
        environ={},
        fingerprint_tier=fingerprint_tier,
        mode="ingest",
        stdin=stdin.resolve() if stdin is not None else None,
    )
    session.guard("pre-run capture", session.prepare, default=None)
    try:
        session.ingest(dict(logs or {}), exit_code)
    except Exception as exc:
        raise IngestError(f"{type(exc).__name__}: {exc}") from exc
    if not session._store_ok:
        raise IngestError("the run record could not be written")
    return session.record


def _run_unrecorded(cmd: Sequence[str], cwd: Path | None) -> RunResult:
    try:
        returncode = subprocess.call(list(cmd), cwd=cwd)
    except OSError as exc:
        code = 127 if isinstance(exc, FileNotFoundError) else 126
        log.error("%s: %s", cmd[0], exc.strerror or exc)
        return RunResult(exit_code=code)
    if returncode < 0:
        return RunResult(exit_code=128 - returncode, signal=-returncode)
    return RunResult(exit_code=returncode)
