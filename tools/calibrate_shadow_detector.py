"""Calibrate the shadow detector using the disjoint holdout protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from tools.calibrate_detector import run_calibration
except ModuleNotFoundError:
    from calibrate_detector import run_calibration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_calibration(args.manifest, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
