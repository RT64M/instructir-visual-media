"""Installed command-line orientation entry point."""

from __future__ import annotations

from .catalog import STUDIES


def main() -> None:
    for study, info in STUDIES.items():
        print(f"{study}: {info['short']} - {info['task']}")
        print(f"  paper: {info['paper']}")
        print(f"  run:   uv run python scripts/run_study.py --study {study}")
