# SPDX-License-Identifier: Apache-2.0
"""The ``heartbeat`` file of a running run, and telling live runs from lost ones.

While the model runs, ``sounding run`` rewrites ``<run_dir>/heartbeat`` every
``INTERVAL_S`` seconds with a small JSON object (``time``, ``host``, ``pid``, and the
last ``step`` / ``model_time_s`` seen in the logs) and removes it when the run ends.

A run whose record still says ``CREATED`` or ``RUNNING`` is *stale* (sounding died
without finishing the record: node crash, SIGKILL, a Slurm time limit without
``exec``) when its process is gone (checked only on the same host) or its heartbeat is
older than ``STALE_AFTER_S``. Staleness is computed when reading, never written into
``run.json``: a slow shared filesystem must not turn a live run into a dead one.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sounding.core.models import RunRecord, Status, format_timestamp

log = logging.getLogger("sounding.heartbeat")

FILENAME = "heartbeat"
INTERVAL_S = 60.0
#: Generous: clocks on cluster nodes and shared filesystems drift and lag.
STALE_AFTER_S = 10 * 60.0

_ACTIVE = (Status.CREATED, Status.RUNNING)


class Heartbeat:
    """Rewrites the heartbeat file from a background thread until :meth:`stop`."""

    def __init__(
        self,
        run_dir: Path,
        info: Callable[[], dict[str, Any]] | None = None,
        interval: float | None = None,
    ) -> None:
        self.path = run_dir / FILENAME
        self.info = info
        self.interval = INTERVAL_S if interval is None else interval
        self._stop = threading.Event()
        self._failed = False
        self._host = _hostname()
        self._thread = threading.Thread(target=self._run, name="sounding-heartbeat")
        self._thread.daemon = True

    def start(self) -> None:
        self.beat()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(5.0)
        with contextlib.suppress(OSError):
            self.path.unlink()

    def beat(self) -> None:
        data: dict[str, Any] = {"time": format_timestamp(_now()), "pid": os.getpid()}
        if self._host:
            data["host"] = self._host
        if self.info is not None:
            with contextlib.suppress(Exception):
                data.update({k: v for k, v in self.info().items() if v is not None})
        tmp = self.path.with_name(f".{FILENAME}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(data) + "\n", encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            if not self._failed:
                self._failed = True
                log.warning("cannot write heartbeat %s (%s)", self.path, exc)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.beat()


@dataclass(frozen=True)
class Liveness:
    stale: bool
    reason: str | None = None
    last_seen: datetime | None = None
    step: int | None = None


def read_heartbeat(run_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((run_dir / FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def liveness(record: RunRecord, run_dir: Path, now: datetime | None = None) -> Liveness | None:
    """``None`` for finished runs; otherwise whether the run still looks alive."""
    if record.status not in _ACTIVE:
        return None
    now = now or _now()
    beat = read_heartbeat(run_dir)
    last_seen: datetime | None = None
    step = None
    if beat is not None:
        with contextlib.suppress(OSError):
            last_seen = datetime.fromtimestamp((run_dir / FILENAME).stat().st_mtime, timezone.utc)
        step = beat.get("step") if isinstance(beat.get("step"), int) else None
        pid, host = beat.get("pid"), beat.get("host")
        if isinstance(pid, int) and host and host == _hostname() and not _pid_alive(pid):
            return Liveness(True, "its sounding process is gone", last_seen, step)
    else:
        with contextlib.suppress(OSError):
            mtime = (run_dir / "run.json").stat().st_mtime
            last_seen = datetime.fromtimestamp(mtime, timezone.utc)
    if last_seen is None:
        return Liveness(False)
    age = (now - last_seen).total_seconds()
    if age > STALE_AFTER_S:
        what = "heartbeat" if beat is not None else "sign of life"
        return Liveness(True, f"no {what} for {format_age(age)}", last_seen, step)
    return Liveness(False, None, last_seen, step)


def format_age(seconds: float) -> str:
    s = int(seconds)
    if s < 120:
        return f"{s} s"
    if s < 7200:
        return f"{s // 60} min"
    if s < 2 * 86400:
        return f"{s // 3600} h {s % 3600 // 60} min"
    return f"{s // 86400} days"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # EPERM: exists, owned by someone else
        return True
    return True


def _hostname() -> str | None:
    try:
        return socket.gethostname()
    except OSError:
        return None


def _now() -> datetime:
    return datetime.now(timezone.utc)
