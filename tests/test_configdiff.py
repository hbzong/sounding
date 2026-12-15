# SPDX-License-Identifier: Apache-2.0
"""Tests for ``sounding diff``: pairing config files and comparing their contents."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import pytest

from sounding.adapters.base import ConfigFile, ParsedConfig, RunContext
from sounding.adapters.generic import GenericAdapter
from sounding.cli.main import main
from sounding.core import lifecycle
from sounding.core.configdiff import FilePair, compare, pair_files
from sounding.core.models import Fingerprint, Sampling
from sounding.store.filestore import FileStore

PY = sys.executable
T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _cf(role: str, path: str | None = None, **kw: object) -> ConfigFile:
    return ConfigFile(role=role, path=PurePosixPath(path) if path else None, **kw)  # type: ignore[arg-type]


def _fp(digest: str, tier: int = 1, size: int = 10) -> Fingerprint:
    sampling = Sampling(
        scheme="sampled-v1", head_bytes=1, tail_bytes=1, n_samples=1, sample_bytes=1
    )
    return Fingerprint(
        tier=tier,  # type: ignore[arg-type]
        size=size,
        mtime=T,
        captured_at=T,
        algorithm="blake2b_256",
        digest=digest,
        sampling=sampling if tier == 1 else None,
    )


def _no_blobs(ref: str) -> bytes:
    raise AssertionError("blob read not expected")


# ---------------------------------------------------------------------- pairing


def test_pairs_by_role_even_when_renamed() -> None:
    pairs = pair_files(
        [_cf("main", "/a/roms_a.in"), _cf("varinfo", "/a/varinfo.yaml")],
        [_cf("main", "/b/roms_b.in"), _cf("biology", "/b/bio_Fennel.in")],
    )
    assert [(p.role, p.a is not None, p.b is not None) for p in pairs] == [
        ("main", True, True),
        ("varinfo", True, False),
        ("biology", False, True),
    ]


def test_repeated_roles_pair_by_file_name() -> None:
    a = [_cf("module", "/a/sediment.nml"), _cf("module", "/a/icm.nml")]
    b = [_cf("module", "/b/icm.nml"), _cf("module", "/b/wwminput.nml")]
    pairs = pair_files(a, b)
    names = [
        (p.a.path.name if p.a and p.a.path else None, p.b.path.name if p.b and p.b.path else None)
        for p in pairs
    ]
    assert names == [("sediment.nml", None), ("icm.nml", "icm.nml"), (None, "wwminput.nml")]


# ---------------------------------------------------------------------- compare


def test_same_blob_is_identical_without_reading() -> None:
    pair = compare(
        FilePair("main", _cf("main", "/x", blob="sha256:1"), _cf("main", "/y", blob="sha256:1")),
        _no_blobs,
    )
    assert pair.status == "same" and pair.diff == []


def test_text_diff() -> None:
    blobs = {"sha256:1": b"DT == 300\nNTIMES == 10\n", "sha256:2": b"DT == 240\nNTIMES == 10"}
    pair = compare(
        FilePair(
            "main", _cf("main", "/r/a.in", blob="sha256:1"), _cf("main", "/r/b.in", blob="sha256:2")
        ),
        blobs.__getitem__,
        ("A", "B"),
    )
    assert pair.status == "changed"
    text = "".join(pair.diff)
    assert "--- A: /r/a.in" in text and "+++ B: /r/b.in" in text
    assert "-DT == 300" in text and "+DT == 240" in text


def test_binary_and_unreadable_blobs() -> None:
    a, b = _cf("x", "/x", blob="sha256:1"), _cf("x", "/x", blob="sha256:2")
    blobs = {"sha256:1": b"\0\1", "sha256:2": b"\0\2"}
    assert compare(FilePair("x", a, b), blobs.__getitem__).reason == "binary files differ"
    pair = compare(FilePair("x", a, b), {}.__getitem__)
    assert pair.status == "unknown" and "unreadable" in (pair.reason or "")


@pytest.mark.parametrize(
    ("fa", "fb", "status"),
    [
        (_fp("aa"), _fp("aa"), "same"),
        (_fp("aa"), _fp("bb"), "changed"),
        (_fp("aa", tier=1), _fp("aa", tier=2), "unknown"),  # not comparable
    ],
)
def test_large_files_compare_by_fingerprint(fa: Fingerprint, fb: Fingerprint, status: str) -> None:
    pair = compare(
        FilePair("grid", _cf("grid", "/g", fingerprint=fa), _cf("grid", "/g", fingerprint=fb)),
        _no_blobs,
    )
    assert pair.status == status


def test_missing_files() -> None:
    gone, here = _cf("x", "/x", exists=False), _cf("x", "/x", blob="sha256:1")
    assert compare(FilePair("x", gone, here), _no_blobs, ("A", "B")).reason == "missing in run A"
    assert compare(FilePair("x", gone, gone), _no_blobs).status == "same"
    assert compare(FilePair("x", None, here), _no_blobs).status == "only_b"


# -------------------------------------------------------------------------- CLI


class _ConfigModel(GenericAdapter):
    name = "toycfg"

    def detect(self, ctx: RunContext) -> float:
        return 0.9

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        return [ConfigFile(role="main", path=PurePosixPath(ctx.cmd[-1]))]

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        return ParsedConfig(context=ctx, files=files)


def _record(tmp_path: Path, name: str, text: str) -> str:
    (tmp_path / name).write_text(text)
    result = lifecycle.run(
        [PY, "-c", "pass", name],
        store=FileStore(tmp_path / "s"),
        project="p",
        adapters=[_ConfigModel()],
        cwd=tmp_path,
        environ={},
    )
    assert result.record is not None
    return result.record.run_id


def test_cli_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _record(tmp_path, "ocean_a.in", "DT == 300\nNTIMES == 10\n")
    b = _record(tmp_path, "ocean_b.in", "DT == 240\nNTIMES == 10\n")
    c = _record(tmp_path, "ocean_c.in", "DT == 300\nNTIMES == 10\n")
    store = ["--store", str(tmp_path / "s")]

    assert main([*store, "diff", a, b]) == 1
    out = capsys.readouterr().out
    assert f"A {a}" in out and "main  changed" in out
    assert "-DT == 300\n+DT == 240\n" in out

    assert main([*store, "diff", a, c]) == 0
    assert "main  identical" in capsys.readouterr().out

    assert main([*store, "diff", "--stat", a, b]) == 1
    assert "-DT" not in capsys.readouterr().out

    assert main([*store, "diff", a, "nope"]) == 2
    assert "nope" in capsys.readouterr().err
