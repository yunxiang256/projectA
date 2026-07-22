"""Copy and seal the user-provided DreamerV3 snapshot."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from shift_dreamer.provenance import build_manifest, source_files, write_manifest

REQUIRED_PATHS = (
    Path("dreamerv3") / "agent.py",
    Path("dreamerv3") / "rssm.py",
    Path("embodied") / "core" / "replay.py",
    Path("embodied"),
    Path("LICENSE"),
)


def ingest(source: Path, destination: Path, version: str) -> Path:
    source = source.resolve(strict=True)
    destination = destination.resolve(strict=False)
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside the source tree")

    for relative in REQUIRED_PATHS:
        if not (source / relative).exists():
            raise ValueError(f"missing required upstream path: {relative.as_posix()}")

    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"destination is not empty: {destination}")

    destination.mkdir(parents=True, exist_ok=True)
    for path in source_files(source):
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    manifest = build_manifest(destination, source=str(source), version=version)
    return write_manifest(destination, manifest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--version", default="3.3.1")
    args = parser.parse_args()
    manifest = ingest(args.source, args.destination, args.version)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
