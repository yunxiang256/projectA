from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shift_dreamer.preflight import (  # noqa: E402
    check_server_runtime,
    collect_runtime_facts,
)
from shift_dreamer.provenance import verify_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream",
        type=Path,
        default=ROOT / "third_party/dreamerv3_upstream",
    )
    args = parser.parse_args(argv)

    errors = verify_manifest(args.upstream)
    try:
        facts = collect_runtime_facts()
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        errors.append(f"runtime collection failed: {type(exc).__name__}")
    else:
        errors.extend(check_server_runtime(facts))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
