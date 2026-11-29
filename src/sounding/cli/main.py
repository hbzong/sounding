# SPDX-License-Identifier: Apache-2.0
"""Entry point for the ``sounding`` command."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sounding import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sounding",
        description="Lightweight experiment tracking for ocean models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    parser.error(f"unknown command: {args.command}")  # unreachable until commands exist


if __name__ == "__main__":
    raise SystemExit(main())
