import pytest

from shift_dreamer.environment import render_server_requirements

UPSTREAM = [
    "chex",
    "jax[cuda12]==0.4.33",
    "numpy<2  # compatibility",
    "nvidia-cuda-nvcc-cu12<=12.2",
]


def test_server_profile_preserves_cuda_upstream_requirements() -> None:
    assert render_server_requirements(["", *UPSTREAM, ""]) == UPSTREAM


def test_server_profile_requires_pinned_cuda_jax() -> None:
    with pytest.raises(ValueError, match="jax CUDA 12 pin"):
        render_server_requirements(["chex", "jax==0.4.33"])
