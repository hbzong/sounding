# SPDX-License-Identifier: Apache-2.0
"""Mechanical checks for project conventions."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPDX = "# SPDX-License-Identifier: Apache-2.0"


def _python_files() -> list[Path]:
    return sorted([*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("tests").rglob("*.py")])


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_spdx_header(path: Path) -> None:
    first_line = path.read_text(encoding="utf-8").splitlines()[:1]
    assert first_line == [SPDX], f"{path} must start with the SPDX header"


@pytest.mark.parametrize("package", ["sounding.core", "sounding.store", "sounding.adapters"])
def test_core_imports_only_stdlib(package: str) -> None:
    """Importing the core must not pull in any third-party module."""
    code = f"""
import sys
before = set(sys.modules)
import importlib, pkgutil
pkg = importlib.import_module({package!r})
for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
    importlib.import_module(info.name)
new = {{m.split(".")[0] for m in set(sys.modules) - before}}
bad = sorted(m for m in new if m not in sys.stdlib_module_names and m != "sounding")
print(",".join(bad))
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "", f"{package} imports non-stdlib modules: {out}"
