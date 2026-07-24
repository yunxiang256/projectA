"""Leave-one-seed-out frozen reference construction for latent artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shift_dreamer.distributional_latent import (
    DistributionalLatentRecord,
    load_distributional_records,
)
from tools.evaluate_distributional_latent import (
    DistributionalLatentEvalConfig,
    evaluate_distributional_latent_records,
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

def evaluate_loso_artifacts(
    artifacts: Sequence[SeedArtifact],
    config: DistributionalLatentEvalConfig | None = None,
    shift_step: int = 300,
) -> dict[str, object]:
    artifacts = _validated_artifacts(artifacts)
    if shift_step <= 0:
        raise ValueError("shift_step must be positive")
    config = config or DistributionalLatentEvalConfig(
        knn_k=3,
        calibration_quantile=0.999,
        persistence=2,
        cusum_drift=0.1,
        cusum_threshold=1.0,
    )
    seed_reports: list[dict[str, Any]] = []
    for held_out_seed in (artifact.seed for artifact in artifacts):
        train, calibration, held_out = build_loso_banks(
            artifacts, held_out_seed
        )
        stationary = load_distributional_records(held_out.stationary_path)
        shifted = load_distributional_records(held_out.shift_path)
        shift_report = evaluate_distributional_latent_records(
            train, calibration, shifted, shift_step, config
        )
        control_report = evaluate_distributional_latent_records(
            train, calibration, stationary, None, config
        )
        reference = [
            artifact for artifact in artifacts if artifact.seed != held_out_seed
        ]
        seed_reports.append(
            {
                "seed": held_out_seed,
                "train_hashes": [
                    {
                        "seed": artifact.seed,
                        "sha256": _sha256(artifact.stationary_path),
                        "slice": [0, 100],
                    }
                    for artifact in reference
                ],
                "calibration_hashes": [
                    {
                        "seed": artifact.seed,
                        "sha256": _sha256(artifact.stationary_path),
                        "slice": [100, 200],
                    }
                    for artifact in reference
                ],
                "held_out_hashes": {
                    "stationary": _sha256(held_out.stationary_path),
                    "shifted": _sha256(held_out.shift_path),
                },
                "shift": shift_report,
                "stationary_control": control_report,
            }
        )
    passes = bool(seed_reports) and all(
        bool(report["shift"]["passes_latent_gate"])
        and bool(report["stationary_control"]["passes_latent_gate"])
        for report in seed_reports
    )
    return {
        "schema_version": 1,
        "protocol": {
            "seeds": [artifact.seed for artifact in artifacts],
            "shift_step": shift_step,
            "reference_mode": "leave-one-seed-out-frozen",
            "online_reference_updates": False,
        },
        "seed_reports": seed_reports,
        "passes_latent_gate": passes,
    }

def _single_artifact(path: Path) -> Path:
    artifacts = sorted(path.glob("*.jsonl"))
    if len(artifacts) != 1:
        raise ValueError(f"expected exactly one artifact in {path}")
    return artifacts[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--shift-step", type=int, default=300)
    args = parser.parse_args(argv)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    artifacts = tuple(
        SeedArtifact(
            seed,
            _single_artifact(
                args.input_root / f"seed{seed}" / "latent_stationary"
            ),
            _single_artifact(args.input_root / f"seed{seed}" / "latent_shift"),
        )
        for seed in seeds
    )
    report = evaluate_loso_artifacts(
        artifacts,
        shift_step=args.shift_step,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if report["passes_latent_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
