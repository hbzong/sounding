# SPDX-License-Identifier: Apache-2.0
"""The store interface. v1 has one implementation, :class:`~sounding.store.filestore.FileStore`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from sounding.core.models import RunRecord


class RunNotFound(LookupError):
    """No run (or more than one run) matches the requested id."""


class Store(Protocol):
    def put_blob(self, data: bytes) -> str:
        """Store bytes content-addressed; return the blob ref (``sha256:<hex>``)."""
        ...

    def run_dir(self, project: str, run_id: str) -> Path:
        """Local directory for the run's files (logs, metrics, events)."""
        ...

    def write_run(self, record: RunRecord) -> None:
        """Create or replace the record of a run, atomically."""
        ...

    def read_run(self, project: str, run_id: str) -> RunRecord: ...

    def iter_runs(self, project: str | None = None) -> Iterator[RunRecord]:
        """All readable runs, newest first. Unreadable records are skipped with a warning."""
        ...

    def find_run(self, prefix: str) -> RunRecord:
        """The one run whose id starts or ends with ``prefix`` (case-insensitive)."""
        ...
