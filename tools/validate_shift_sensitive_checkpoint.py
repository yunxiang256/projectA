"""Validate frozen Shift-Sensitive DreamerV3 checkpoint artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from shift_dreamer.latent_transition import load_latent_records
from shift_dreamer.upstream import require_verified_upstream

_CHECKPOINT_DIR = "ckpt"
_DEFAULT_UPSTREAM = Path("third_party/dreamerv3_upstream")
_VECTOR_FIELDS = ("posterior", "action", "prior_next", "posterior_next")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exit_code(run_dir: Path) -> int:
    path = run_dir / "exit_code.txt"
    if not path.is_file():
        raise ValueError(f"exit code missing: {run_dir}")
    raw = path.read_text(encoding="utf-8").strip()
    try:
        code = int(raw)
    except ValueError as error:
        raise ValueError(f"invalid exit code: {run_dir}") from error
    if code != 0:
        raise ValueError(f"non-zero exit code: {code}")
    return code


def _checkpoint_path(run_dir: Path) -> Path:
    checkpoint = run_dir / _CHECKPOINT_DIR
    if checkpoint.is_dir() and any(path.is_file() for path in checkpoint.rglob("*")):
        return checkpoint
    config_path = run_dir / "config.json"
    if config_path.is_file():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("from_checkpoint"), str):
            candidate = Path(raw["from_checkpoint"]).resolve()
            if candidate.is_dir() and any(
                path.is_file() for path in candidate.rglob("*")
            ):
                return candidate
    raise ValueError(f"checkpoint missing: {run_dir}")


def _checkpoint_hashes(run_dir: Path) -> tuple[Path, dict[str, str]]:
    checkpoint = _checkpoint_path(run_dir)
    files = sorted(path for path in checkpoint.rglob("*") if path.is_file())
    return checkpoint, {
        str(path.relative_to(checkpoint)): _sha256(path)
        for path in files
    }


def _artifact_paths(artifact_dir: Path) -> list[Path]:
    if not artifact_dir.is_dir():
        raise ValueError(f"latent artifact directory missing: {artifact_dir}")
    paths = sorted(path for path in artifact_dir.glob("*.jsonl") if path.is_file())
    if not paths:
        raise ValueError(f"latent artifacts missing or empty: {artifact_dir}")
    return paths


def _validate_records(paths: list[Path]) -> tuple[int, dict[str, int]]:
    total = 0
    dimensions: dict[str, int] | None = None
    for path in paths:
        records = load_latent_records(path)
        if not records:
            raise ValueError(f"latent artifact empty: {path}")
        for record in records:
            current = {
                field: len(getattr(record, field))
                for field in _VECTOR_FIELDS
            }
            if dimensions is None:
                dimensions = current
            elif current != dimensions:
                raise ValueError(f"latent feature dimensions mismatch: {path}")
            total += 1
    if dimensions is None:
        raise ValueError("latent artifacts missing records")
    return total, dimensions


def _upstream_from_run(run_dir: Path) -> Path:
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return _DEFAULT_UPSTREAM
    try:
        raw: object = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid run config: {config_path}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"invalid run config: {config_path}")
    value = raw.get("upstream", _DEFAULT_UPSTREAM)
    if not isinstance(value, str | Path):
        raise ValueError(f"invalid upstream path: {config_path}")
    return Path(value)


def validate_checkpoint_artifact(
    run_dir: Path, latent_artifact_dir: Path
) -> dict[str, object]:
    """Validate a completed run without reading oracle/schedule artifacts."""
    run_dir = run_dir.resolve()
    latent_artifact_dir = latent_artifact_dir.resolve()
    exit_code = _read_exit_code(run_dir)
    checkpoint_path, checkpoint_hashes = _checkpoint_hashes(run_dir)
    paths = _artifact_paths(latent_artifact_dir)
    record_count, dimensions = _validate_records(paths)
    require_verified_upstream(_upstream_from_run(run_dir))
    return {
        "run_dir": str(run_dir),
        "exit_code": exit_code,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hashes,
        "artifact_count": len(paths),
        "record_count": record_count,
        "vector_dimensions": dimensions,
        "artifact_sha256": {
            path.name: _sha256(path)
            for path in paths
        },
        "upstream_verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--latent-artifact-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = validate_checkpoint_artifact(args.run_dir, args.latent_artifact_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
