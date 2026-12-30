# SPDX-License-Identifier: Apache-2.0
"""Capturing and replaying model logs.

**Capture (during the run).** :class:`StreamTee` sits between the model and the real
stdout/stderr. The model writes into a pseudo-terminal when the real stream is a terminal
(so it stays line-buffered and ``isatty()`` stays true) and into a pipe otherwise (the
same buffering a redirect to a file gives). A pump thread copies every byte unchanged to
the real stream and hands a copy to a bounded queue; a separate writer thread appends
the queue to a raw log file. The pump never waits for the disk: when the queue is full,
the copy for the log is dropped (and reported), never the model's output.

**Replay (after the run, and for ``sounding ingest``).** :func:`replay_log` splits a
saved log into lines and feeds them to the adapter's parser. One code path for both uses.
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
from sounding.core.models import Event, Metric

log = logging.getLogger("sounding.logfollow")

_CHUNK = 64 * 1024
_QUEUE_CHUNKS = 1024  # at most ~64 MiB waiting for the disk
#: Stop calling a parser after this many exceptions on one log.
MAX_PARSER_ERRORS = 20


class _LogWriter:
    """Appends byte chunks to a file from its own thread; never blocks the producer."""

    def __init__(self, path: Path) -> None:
        self.path = path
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
            if self.failed:
                continue  # keep draining so put_nowait never fills up for good
            try:
                self._fh.write(item)
                self._fh.flush()
            except OSError as exc:
                self.failed = True
                log.warning("cannot write log %s (%s); the log will be incomplete", self.path, exc)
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

    def __init__(self, dest_fd: int, log_path: Path) -> None:
        self.dest_fd = dest_fd
        self.writer = _LogWriter(log_path)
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


def _read_chunks(path: Path) -> Iterator[bytes]:
    opener: Callable[..., Any] = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            yield chunk


def replay_log(path: Path, parser: LogParser, label: str) -> Iterator[Metric | Event]:
    """Feed a saved log to ``parser`` line by line; yield what it emits.

    Parser exceptions are logged and skipped; after ``MAX_PARSER_ERRORS`` the parser is
    abandoned for this log.
    """
    errors = 0

    def call(fn: Callable[..., list[Metric | Event]], *args: Any) -> list[Metric | Event]:
        nonlocal errors
        try:
            result = fn(*args)
        except Exception as exc:
            errors += 1
            if errors == 1:
                log.warning("log parser for %s failed: %s: %s", label, type(exc).__name__, exc)
            return []
        return [r for r in result if isinstance(r, (Metric, Event))]

    for line in iter_lines(_read_chunks(path)):
        yield from call(parser.feed, line)
        if errors >= MAX_PARSER_ERRORS:
            log.warning("giving up parsing %s after %d parser errors", label, errors)
            return
    yield from call(parser.close)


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
