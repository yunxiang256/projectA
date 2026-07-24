import json
from pathlib import Path

import pytest

from shift_dreamer.benchmark.schedule import abrupt_schedule
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.experiments.identity import config_digest
from shift_dreamer.router import RouterConfig
from tools.run_detector_shift import detector_shift_config
from tools.run_gate1_screening import (
    build_gate1_cases,
    merge_existing_results,
    write_manifest,
)
from tools.run_shift_baseline import shift_baseline_config


def test_gate1_expands_three_tasks_two_methods_two_shifts_three_seeds() -> None:
    cases = build_gate1_cases(steps=500)

    assert len(cases) == 36
    assert len({case["case_id"] for case in cases}) == 36
    assert {case["task"] for case in cases} == {
        "dmc_cartpole_swingup",
        "dmc_walker_walk",
        "dmc_cheetah_run",
    }
    assert {case["method"] for case in cases} == {
        "dreamerv3-shift-benchmark",
        "shift-dreamer-trainable-adapter",
    }
    assert {case["schedule_kind"] for case in cases} == {"abrupt", "gradual"}
    assert {case["seed"] for case in cases} == {0, 1, 2}


def test_gate1_digest_matches_existing_launchers() -> None:
    cases = build_gate1_cases(steps=500)
    schedule = abrupt_schedule("mass", 250, 1.5)
    baseline = cases[0]
    shift = cases[6]

    assert baseline["config_digest"] == config_digest(
        shift_baseline_config("dmc_cartpole_swingup", 0, 500, schedule)
    )
    assert shift["config_digest"] == config_digest(
        detector_shift_config(
            "dmc_cartpole_swingup",
            0,
            500,
            schedule,
            detector_config=DetectorConfig(),
            router_config=RouterConfig(
                capacity=2, top_k=2, context_dim=3, rank=2
            ),
            trainable_adapters=True,
        )
    )


def test_gate1_manifest_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    output = tmp_path / "gate1.json"
    cases = build_gate1_cases(steps=500)

    write_manifest(cases, output)

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["steps"] == 500
    assert payload["cases"] == cases


def test_gate1_preserves_completed_case_results(tmp_path: Path) -> None:
    output = tmp_path / "gate1.json"
    cases = build_gate1_cases(steps=500)
    cases[0]["run_dir"] = "outputs/gate1/baseline/example"
    cases[0]["returncode"] = 0
    write_manifest(cases, output)

    fresh_cases = build_gate1_cases(steps=500)
    merge_existing_results(fresh_cases, output)

    assert fresh_cases[0]["run_dir"] == "outputs/gate1/baseline/example"
    assert fresh_cases[0]["returncode"] == 0


def test_gate1_drops_completed_results_when_digest_changes(tmp_path: Path) -> None:
    output = tmp_path / "gate1.json"
    cases = build_gate1_cases(steps=500)
    cases[0]["config_digest"] = "stale-digest"
    cases[0]["run_dir"] = "outputs/gate1/baseline/stale"
    cases[0]["returncode"] = 0
    write_manifest(cases, output)

    fresh_cases = build_gate1_cases(steps=500)
    merge_existing_results(fresh_cases, output)

    assert "run_dir" not in fresh_cases[0]
    assert "returncode" not in fresh_cases[0]


@pytest.mark.parametrize("tasks", [["bad_task"], ["dmc_cartpole_swingup", "bad"]])
def test_gate1_rejects_unknown_tasks(tasks: list[str]) -> None:
    with pytest.raises(ValueError, match="unsupported task"):
        build_gate1_cases(tasks=tasks)
