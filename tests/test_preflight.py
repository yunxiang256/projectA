import tools.preflight as preflight
from shift_dreamer.preflight import RuntimeFacts, check_server_runtime


def test_valid_two_gpu_server_runtime_has_no_errors() -> None:
    facts = RuntimeFacts(
        python=(3, 11),
        jax_version="0.4.33",
        platform="gpu",
        device_count=2,
        gpu_names=("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090"),
    )

    assert check_server_runtime(facts) == []


def test_python_313_and_wrong_jax_are_rejected() -> None:
    facts = RuntimeFacts(
        python=(3, 13),
        jax_version="0.5.0",
        platform="cpu",
        device_count=1,
        gpu_names=("CPU",),
    )

    assert check_server_runtime(facts) == [
        "expected Python 3.11, found 3.13",
        "expected JAX 0.4.33, found 0.5.0",
        "expected CUDA backend, found cpu",
        "expected 2 or 3 visible GPUs, found 1",
        "expected RTX 4090, found CPU",
    ]


def test_server_rejects_non_4090_device() -> None:
    facts = RuntimeFacts(
        python=(3, 11),
        jax_version="0.4.33",
        platform="gpu",
        device_count=2,
        gpu_names=("NVIDIA A100", "NVIDIA GeForce RTX 4090"),
    )

    assert check_server_runtime(facts) == ["expected RTX 4090, found NVIDIA A100"]


def test_main_reports_runtime_collection_failure(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        preflight,
        "collect_runtime_facts",
        lambda: (_ for _ in ()).throw(ImportError("boom")),
    )

    assert preflight.main([]) == 1
    assert capsys.readouterr().out == "ERROR: runtime collection failed: ImportError\n"
