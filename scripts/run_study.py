#!/usr/bin/env python3
"""Run one portfolio study."""

from __future__ import annotations

import argparse

from diverse_visual_media_2024plus.catalog import STUDIES
from diverse_visual_media_2024plus.studies import RUNNERS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, choices=STUDIES)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--force-fallback", action="store_true")
    arguments = parser.parse_args()
    if arguments.samples is not None and arguments.samples <= 0:
        parser.error("--samples must be positive")
    summary = RUNNERS[arguments.study](samples=arguments.samples, force_fallback=arguments.force_fallback)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
