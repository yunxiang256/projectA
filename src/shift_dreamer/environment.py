"""Linux server environment profile generation."""

from __future__ import annotations


def render_server_requirements(lines: list[str]) -> list[str]:
    cleaned = [line for line in lines if line.strip()]
    if "jax[cuda12]==0.4.33" not in cleaned:
        raise ValueError("upstream requirements must contain the jax CUDA 12 pin")
    return cleaned
