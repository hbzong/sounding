# SPDX-License-Identifier: Apache-2.0
"""Capturing, following and replaying model logs.

**Capture (during the run).** :class:`StreamTee` sits between the model and the real
stdout/stderr. The model writes into a pseudo-terminal when the real stream is a terminal
(so it stays line-buffered and ``isatty()`` stays true) and into a pipe otherwise (the
same buffering a redirect to a file gives). A pump thread copies every byte unchanged to
the real stream and hands a copy to a bounded queue; a separate writer thread appends
the queue to a raw log file and feeds the adapter's parser. The pump never waits for the
disk or the parser: when the queue is full, the copy is dropped (and reported), never
the model's output.

**Following.** :class:`FileFollower` tails a log file the model writes itself (SCHISM
``mirror.out``, SWAN ``PRINT``), which may not exist yet at launch.

**Replay (``sounding ingest``).** :func:`replay_log` feeds a saved log to a parser.

All three drive the parser through :class:`LineFeeder`: one code path, live or not.
"""

from __future__ import annotations

import contextlib
import errno
import gzip
import logging
import os
import queue
import shutil
import threading
import tty
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from sounding.adapters.base import LogParser
from sounding.core.fingerprint import utc_now
from sounding.core.models import Event, Metric

log = logging.getLogger("sounding.logfollow")

_CHUNK = 64 * 1024
_QUEUE_CHUNKS = 1024  # at most ~64 MiB waiting for the disk
#: Stop calling a parser after this many exceptions on one log.
MAX_PARSER_ERRORS = 20
#: A "line" longer than this (binary output, a progress bar without newlines) is cut.
MAX_LINE_BYTES = 1024 * 1024
#: How often a followed log file is checked for new content.
FOLLOW_INTERVAL_S = 1.0

Records = list[Metric | Event]


class LineFeeder:
    """Drives one :class:`LogParser` from raw bytes.

    Splits bytes into lines (``\n`` or ``\r\n``; invalid UTF-8 replaced), calls
    ``parser.feed`` per line and ``parser.close`` at the end, and passes what it returns
    to ``emit``. With ``stamp`` (live logs), records without ``time`` get the time they
    were read. Parser exceptions are logged once and skipped; after
    ``MAX_PARSER_ERRORS`` the parser is abandoned. ``emit`` failures never propagate.
    Not thread-safe: call from one thread.
    """

    def __init__(
        self,
        parser: LogParser,
        label: str,
        emit: Callable[[Records], None],
        *,
        stamp: bool,
    ) -> None:
        self.parser = parser
        self.label = label
        self.emit = emit
        self.stamp = stamp
        self.errors = 0
        self.closed = False
        self._pending = b""
        self._emit_failed = False

    def feed_bytes(self, data: bytes) -> None:
        if self.closed:
            return
        self._pending += data
        if b"\n" in data:
            *lines, self._pending = self._pending.split(b"\n")
            for raw in lines:
                self._line(raw)
        if len(self._pending) > MAX_LINE_BYTES:
            raw, self._pending = self._pending, b""
            self._line(raw)

    def end_line(self) -> None:
        """Treat buffered bytes as a complete line (the file they came from was replaced)."""
        if self._pending and not self.closed:
            raw, self._pending = self._pending, b""
            self._line(raw)

    def close(self) -> None:
        if self.closed:
            return
        self.end_line()
        self._call(self.parser.close)
        self.closed = True

    def _line(self, raw: bytes) -> None:
        self._call(self.parser.feed, raw.rstrip(b"\r").decode("utf-8", errors="replace"))

    def _call(self, fn: Callable[..., Records], *args: Any) -> None:
        if self.errors >= MAX_PARSER_ERRORS:
            return
        try:
            result = fn(*args)
        except Exception as exc:
            self.errors += 1
            if self.errors == 1:
                log.warning("log parser for %s failed: %s: %s", self.label, type(exc).__name__, exc)
            elif self.errors == MAX_PARSER_ERRORS:
                log.warning("giving up parsing %s after %d parser errors", self.label, self.errors)
            return
        records = [r for r in result or () if isinstance(r, (Metric, Event))]
        if not records:
            return
        if self.stamp:
            now = utc_now()
            for r in records:
                if r.time is None:
                    r.time = now
        try:
            self.emit(records)
        except Exception as exc:
            if not self._emit_failed:
                self._emit_failed = True
                log.warning("cannot record parsed %s (%s)", self.label, exc)


class _LogWriter:
    """Appends byte chunks to a file from its own thread; never blocks the producer."""

    def __init__(self, path: Path, feeder: LineFeeder | None = None) -> None:
        self.path = path
        self.feeder = feeder
        self.dropped_bytes = 0
        self.failed = False
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=_QUEUE_CHUNKS)
        self._fh: IO[bytes] = path.open("ab")
        self._thread = threading.Thread(target=self._run, name=f"sounding-log-{path.name}")
        self._thread.daemon = True
        self._thread.start()

    def put(self, data: bytes) -> None:
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            self.dropped_bytes += len(data)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            if not self.failed:
                try:
                    self._fh.write(item)
                    self._fh.flush()
                except OSError as exc:
                    self.failed = True
                    log.warning(
                        "cannot write log %s (%s); the log will be incomplete", self.path, exc
                    )
            if self.feeder is not None:
                self.feeder.feed_bytes(item)
        if self.feeder is not None:
            self.feeder.close()
        with contextlib.suppress(OSError):
            self._fh.close()

    def close(self, timeout: float) -> None:
        with contextlib.suppress(queue.Full):
            self._queue.put(None, timeout=timeout)
        self._thread.join(timeout)
        if self.dropped_bytes:
            log.warning(
                "log %s is incomplete: %d bytes not saved (disk too slow)",
                self.path,
                self.dropped_bytes,
            )


class StreamTee:
    """Copies one output stream of the child to ``dest_fd`` and to a raw log file."""

    def __init__(self, dest_fd: int, log_path: Path, feeder: LineFeeder | None = None) -> None:
        self.dest_fd = dest_fd
        self.writer = _LogWriter(log_path, feeder)
        self.uses_pty = False
        if os.isatty(dest_fd):
            import pty

            self._read_fd, self.child_fd = pty.openpty()
            tty.setraw(self.child_fd)  # no \n -> \r\n translation: bytes pass unchanged
            self._copy_winsize(dest_fd, self.child_fd)
            self.uses_pty = True
        else:
            self._read_fd, self.child_fd = os.pipe()
        self._thread = threading.Thread(target=self._pump, name=f"sounding-tee-{dest_fd}")
        self._thread.daemon = True

    @staticmethod
    def _copy_winsize(src: int, dst: int) -> None:
        with contextlib.suppress(Exception):
            import fcntl
            import termios

            size = fcntl.ioctl(src, termios.TIOCGWINSZ, b"\0" * 8)
            fcntl.ioctl(dst, termios.TIOCSWINSZ, size)

    def start(self) -> None:
        """Call after the child has been spawned with ``child_fd``."""
        os.close(self.child_fd)  # the child holds its own copy
        self._thread.start()

    def abort(self) -> None:
        """The child was never spawned."""
        for fd in (self.child_fd, self._read_fd):
            with contextlib.suppress(OSError):
                os.close(fd)
        self.writer.close(timeout=1.0)

    def _pump(self) -> None:
        dest_ok = True
        try:
            while True:
                try:
                    data = os.read(self._read_fd, _CHUNK)
                except InterruptedError:
                    continue
                except OSError as exc:
                    if exc.errno == errno.EIO:  # pty: all writers closed
                        break
                    raise
                if not data:
                    break
                if dest_ok:
                    try:
                        _write_all(self.dest_fd, data)
                    except BrokenPipeError:
                        # Our reader went away. Close our end so the child gets EPIPE/SIGPIPE
                        # on its next write, exactly as without sounding.
                        break
                    except OSError as exc:
                        dest_ok = False
                        log.warning("cannot forward output to fd %d: %s", self.dest_fd, exc)
                self.writer.put(data)
        except Exception as exc:  # never leave the child writing into a full pipe
            log.warning("output capture failed (%s); passing output through only", exc)
            self._passthrough()
        finally:
            with contextlib.suppress(OSError):
                os.close(self._read_fd)

    def _passthrough(self) -> None:
        with contextlib.suppress(OSError):
            while data := os.read(self._read_fd, _CHUNK):
                _write_all(self.dest_fd, data)

    def join(self, timeout: float) -> bool:
        """Wait for the stream to end. False if something still holds it open."""
        self._thread.join(timeout)
        alive = self._thread.is_alive()
        self.writer.close(timeout=timeout)
        return not alive


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            written = os.write(fd, view)
        except InterruptedError:
            continue
        view = view[written:]


# -------------------------------------------------------------------- following


class FileFollower:
    """Tails a log file the model writes itself and feeds it to a :class:`LineFeeder`.

    The file may not exist at launch. A file left over from an earlier run is skipped
    until it changes: if it is replaced or truncated, it is read from the start;
    if it only grows, from where the old content ended.

    ``final`` is where the file may be renamed to when the model exits. Once ``path``
    is gone, the follower reads on from ``final`` (from where it stopped, if it is the
    same file). :attr:`source` is the path last read from.
    """

    def __init__(
        self,
        path: Path,
        feeder: LineFeeder,
        interval: float | None = None,
        *,
        final: Path | None = None,
    ) -> None:
        self.path = path
        self.final = final
        self.feeder = feeder
        self.interval = FOLLOW_INTERVAL_S if interval is None else interval
        self.seen = False
        self.source: Path | None = None
        self._stop = threading.Event()
        self._pos = 0
        self._ino: int | None = None
        # (inode, size, mtime_ns) of files present at start: leftovers until they change
        self._stale: dict[Path, tuple[int, int, int]] = {}
        for p in self._paths():
            try:
                st = p.stat()
                self._stale[p] = (st.st_ino, st.st_size, st.st_mtime_ns)
            except OSError:
                pass
        self._thread = threading.Thread(target=self._run, name=f"sounding-follow-{path.name}")
        self._thread.daemon = True

    def _paths(self) -> list[Path]:
        return [self.path] if self.final is None else [self.path, self.final]

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float) -> None:
        """The model has exited: read what is left, close the parser."""
        self._stop.set()
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.interval):
                self._drain()
            self._drain()
        except Exception as exc:
            log.warning("cannot follow %s (%s)", self.path, exc)
        finally:
            self.feeder.close()

    def _drain(self) -> None:
        for path in self._paths():
            try:
                st = path.stat()
                break
            except OSError:
                continue
        else:
            return
        if st.st_ino != self._ino:  # a file we have not been reading
            stale = self._stale.get(path)
            if stale is not None:
                if (st.st_ino, st.st_size, st.st_mtime_ns) == stale:
                    return  # still the leftover from before the run
                del self._stale[path]
            if self._ino is not None:
                self.feeder.end_line()
                self._pos = 0  # replaced
            elif stale is not None and st.st_ino == stale[0] and st.st_size >= stale[1]:
                self._pos = stale[1]  # the leftover grew: read what was appended
        elif st.st_size < self._pos:
            self.feeder.end_line()
            self._pos = 0  # truncated
        self._ino = st.st_ino
        self.source = path
        if st.st_size <= self._pos:
            return
        with path.open("rb") as fh:
            fh.seek(self._pos)
            while chunk := fh.read(_CHUNK):
                self.seen = True
                self.feeder.feed_bytes(chunk)
            self._pos = fh.tell()


# ----------------------------------------------------------------------- replay


def iter_lines(chunks: Iterator[bytes]) -> Iterator[str]:
    """Split a byte stream into text lines without terminators (``\\n`` or ``\\r\\n``).

    Invalid UTF-8 is replaced, never fatal. A final line without a newline is yielded.
    """
    pending = b""
    for chunk in chunks:
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for raw in lines:
            yield raw.rstrip(b"\r").decode("utf-8", errors="replace")
    if pending:
        yield pending.rstrip(b"\r").decode("utf-8", errors="replace")


def replay_log(path: Path, parser: LogParser, label: str) -> Records:
    """Feed a saved log (plain, ``.gz`` or ``.zst``) to ``parser``; return what it emits.

    Same driver as live capture (:class:`LineFeeder`), without time stamps.
    """
    out: Records = []
    feeder = LineFeeder(parser, label, out.extend, stamp=False)
    with open_log(path) as fh:
        while chunk := fh.read(_CHUNK):
            feeder.feed_bytes(chunk)
    feeder.close()
    return out


# ------------------------------------------------------------------ compression


LOG_SUFFIXES = ("", ".zst", ".gz")


class LogUnreadable(Exception):
    """A saved log that cannot be decompressed here (e.g. ``.zst`` without zstandard)."""


def open_log(path: Path) -> IO[bytes]:
    """Open a saved log for reading, decompressing ``.gz`` and ``.zst`` transparently."""
    if path.suffix == ".gz":
        gz: IO[bytes] = gzip.open(path, "rb")  # type: ignore[assignment]  # noqa: SIM115
        return gz
    if path.suffix == ".zst":
        try:
            import zstandard  # type: ignore[import-not-found,unused-ignore]
        except ImportError:
            raise LogUnreadable(
                f"{path} is zstd-compressed: install sounding[fast] or use zstdcat"
            ) from None
        reader: IO[bytes] = zstandard.ZstdDecompressor().stream_reader(path.open("rb"))
        return reader
    return path.open("rb")


def compress_log(src: Path, dest_base: Path) -> Path:
    """Compress ``src`` to ``dest_base`` + ``.zst`` (if zstandard is installed) or ``.gz``."""
    dest_base.parent.mkdir(parents=True, exist_ok=True)
    try:
        import zstandard  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        zstandard = None
    if zstandard is not None:
        dest = dest_base.with_name(dest_base.name + ".zst")
        with src.open("rb") as fin, dest.open("wb") as fout:
            zstandard.ZstdCompressor().copy_stream(fin, fout)
        return dest
    dest = dest_base.with_name(dest_base.name + ".gz")
    with src.open("rb") as fin, gzip.open(dest, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, _CHUNK)
    return dest
