"""Immutable experiment identities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path


def canonical_json(config: Mapping[str, object]) -> str:
    return json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def config_digest(config: Mapping[str, object]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RunIdentity:
    method: str
    task: str
    seed: int
    digest: str

    @property
    def slug(self) -> str:
        return f"{self.method}__{self.task}__s{self.seed}__{self.digest}"


def reserve_run(
    root: Path,
    identity: RunIdentity,
    config: Mapping[str, object],
) -> Path:
    run_dir = root / identity.slug
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"run already exists: {run_dir}") from error
    (run_dir / "identity.json").write_text(
        json.dumps(asdict(identity), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_dir
