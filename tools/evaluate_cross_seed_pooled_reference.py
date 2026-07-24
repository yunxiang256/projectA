"""Leave-one-seed-out frozen reference construction for latent artifacts."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from shift_dreamer.distributional_latent import (
    DistributionalLatentRecord,
    load_distributional_records,
)


@dataclass(frozen=True)
class SeedArtifact:
    seed: int
    stationary_path: Path
    shift_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_artifacts(
    artifacts: Sequence[SeedArtifact],
) -> tuple[SeedArtifact, ...]:
    artifacts = tuple(artifacts)
    if not artifacts:
        raise ValueError("artifacts must not be empty")
    seeds = [artifact.seed for artifact in artifacts]
    if len(seeds) != len(set(seeds)):
        raise ValueError("artifact seeds must be unique")
    paths = [
        path.resolve()
        for artifact in artifacts
        for path in (artifact.stationary_path, artifact.shift_path)
    ]
    if len(paths) != len(set(paths)):
        raise ValueError("artifact paths must be unique")
    hashes = [_sha256(path) for path in paths]
    if len(hashes) != len(set(hashes)):
        raise ValueError("artifact hashes must be unique")
    return tuple(sorted(artifacts, key=lambda artifact: artifact.seed))


def build_loso_banks(
    artifacts: Sequence[SeedArtifact],
    held_out_seed: int,
) -> tuple[
    tuple[DistributionalLatentRecord, ...],
    tuple[DistributionalLatentRecord, ...],
    SeedArtifact,
]:
    artifacts = _validated_artifacts(artifacts)
    held_out = next(
        (artifact for artifact in artifacts if artifact.seed == held_out_seed),
        None,
    )
    if held_out is None:
        raise ValueError(f"held-out seed is missing: {held_out_seed}")
    train: list[DistributionalLatentRecord] = []
    calibration: list[DistributionalLatentRecord] = []
    for artifact in artifacts:
        if artifact.seed == held_out_seed:
            continue
        records = load_distributional_records(artifact.stationary_path)
        if len(records) < 200:
            raise ValueError("stationary artifact must contain at least 200 records")
        train.extend(records[:100])
        calibration.extend(records[100:200])
    if not train or not calibration:
        raise ValueError("LOSO requires at least one reference seed")
    return tuple(train), tuple(calibration), held_out
