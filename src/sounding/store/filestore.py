# SPDX-License-Identifier: Apache-2.0
"""Directory-based store for shared filesystems (NFS, Lustre, GPFS).

Layout::

    <root>/
      blobs/sha256/ab/cd/<hex>              content-addressed config snapshots
      projects/<project>/runs/<run_id>/
        run.json                            the source of truth for the run

Each run writes only its own directory, so concurrent runs never contend for a lock.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

from sounding.core.ids import is_ulid
from sounding.core.models import RecordError, RunRecord
from sounding.store.base import RunNotFound

log = logging.getLogger("sounding.store")

STORE_ENV = "SOUNDING_STORE"
DEFAULT_DIRNAME = ".sounding"
_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers see either the old or the new content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per call: a signal handler may write while another write is in progress.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    try:  # make the rename durable; not supported everywhere
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


class FileStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def default(cls, cwd: Path, environ: Mapping[str, str] | None = None) -> FileStore:
        """``$SOUNDING_STORE`` if set, else ``<cwd>/.sounding``."""
        env = os.environ if environ is None else environ
        configured = env.get(STORE_ENV)
        return cls(Path(configured).expanduser() if configured else cwd / DEFAULT_DIRNAME)

    # ------------------------------------------------------------------ paths

    def run_dir(self, project: str, run_id: str) -> Path:
        if not _PROJECT_RE.match(project):
            raise ValueError(f"invalid project name: {project!r}")
        if not is_ulid(run_id):
            raise ValueError(f"invalid run id: {run_id!r}")
        return self.root / "projects" / project / "runs" / run_id

    def blob_path(self, ref: str) -> Path:
        algo, _, digest = ref.partition(":")
        if algo != "sha256" or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid blob ref: {ref!r}")
        return self.root / "blobs" / algo / digest[:2] / digest[2:4] / digest

    # ------------------------------------------------------------------ blobs

    def put_blob(self, data: bytes) -> str:
        ref = "sha256:" + hashlib.sha256(data).hexdigest()
        path = self.blob_path(ref)
        if not path.exists():  # content-addressed: an existing blob is identical
            atomic_write(path, data)
        return ref

    def read_blob(self, ref: str) -> bytes:
        return self.blob_path(ref).read_bytes()

    # ------------------------------------------------------------------- runs

    def write_run(self, record: RunRecord) -> None:
        path = self.run_dir(record.project, record.run_id) / "run.json"
        atomic_write(path, record.to_json().encode("utf-8"))

    def read_run(self, project: str, run_id: str) -> RunRecord:
        path = self.run_dir(project, run_id) / "run.json"
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise RunNotFound(f"no run {run_id} in project {project}") from None
        return RunRecord.from_json(text)

    def iter_runs(self, project: str | None = None) -> Iterator[RunRecord]:
        projects_dir = self.root / "projects"
        if project is not None:
            project_dirs = [projects_dir / project]
        elif projects_dir.is_dir():
            project_dirs = sorted(p for p in projects_dir.iterdir() if p.is_dir())
        else:
            project_dirs = []
        run_files = [
            run_dir / "run.json"
            for project_dir in project_dirs
            if (project_dir / "runs").is_dir()
            for run_dir in (project_dir / "runs").iterdir()
            if is_ulid(run_dir.name)
        ]
        # ULIDs sort by creation time; newest first.
        for path in sorted(run_files, key=lambda p: p.parent.name, reverse=True):
            try:
                yield RunRecord.from_json(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue  # run directory created, record not written yet
            except (OSError, RecordError) as exc:
                log.warning("skipping unreadable run record %s: %s", path, exc)

    def find_run(self, prefix: str) -> RunRecord:
        """The run whose id starts **or ends** with ``prefix`` (case-insensitive).

        A ULID's first 10 characters encode its creation time, so runs started close
        together share long prefixes; the last characters are random and make short,
        unique handles.
        """
        wanted = prefix.strip().upper()
        if not wanted:
            raise RunNotFound("empty run id")
        matches = [
            r for r in self.iter_runs() if r.run_id.startswith(wanted) or r.run_id.endswith(wanted)
        ]
        if not matches:
            raise RunNotFound(f"no run matches {prefix!r}")
        if len(matches) > 1:
            ids = ", ".join(r.run_id for r in matches[:5])
            more = ", ..." if len(matches) > 5 else ""
            raise RunNotFound(f"{prefix!r} is ambiguous: {ids}{more}")
        return matches[0]
