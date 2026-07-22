"""Runtime and snapshot validation for the Linux server."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from shift_dreamer.provenance import verify_manifest


@dataclass(frozen=True)
class RuntimeFacts:
    python: tuple[int, int]
    jax_version: str
    platform: str
    device_count: int
    gpu_names: tuple[str, ...]


def collect_runtime_facts() -> RuntimeFacts:
    import jax

    devices = jax.devices()
    return RuntimeFacts(
        python=sys.version_info[:2],
        jax_version=jax.__version__,
        platform=jax.default_backend(),
        device_count=len(devices),
        gpu_names=tuple(device.device_kind for device in devices),
    )


def check_server_runtime(facts: RuntimeFacts) -> list[str]:
    errors: list[str] = []
    if facts.python != (3, 11):
        errors.append(
            f"expected Python 3.11, found {facts.python[0]}.{facts.python[1]}"
        )
    if facts.jax_version != "0.4.33":
        errors.append(f"expected JAX 0.4.33, found {facts.jax_version}")
    if facts.platform not in {"gpu", "cuda"}:
        errors.append(f"expected CUDA backend, found {facts.platform}")
    if facts.device_count not in {2, 3}:
        errors.append(f"expected 2 or 3 visible GPUs, found {facts.device_count}")
    for name in facts.gpu_names:
        if "RTX 4090" not in name:
            errors.append(f"expected RTX 4090, found {name}")
    return errors


def check_server_snapshot(root: Path) -> list[str]:
    return verify_manifest(root)
