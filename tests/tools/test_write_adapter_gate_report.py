import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from shift_dreamer.router import RouterConfig, SparseLikelihoodRouter
from tools.write_adapter_gate_report import write_adapter_gate_report


def make_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / "ckpt" / "checkpoint-1").mkdir(parents=True)
    (run_dir / "ckpt" / "checkpoint-1" / "agent.pkl").write_bytes(b"state")
    config = RouterConfig(
        capacity=2,
        top_k=2,
        context_dim=3,
        rank=4,
        novelty_threshold=2.0,
    )
    run_config = {
        "method": "shift-dreamer-adapter-replay",
        "task": "dmc_cartpole_swingup",
        "seed": 0,
        "router_config": asdict(config),
        "boundary_replay": True,
    }
    (run_dir / "identity.json").write_text(
        json.dumps(
            {
                "method": run_config["method"],
                "task": run_config["task"],
                "seed": run_config["seed"],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(run_config), encoding="utf-8"
    )
    (run_dir / "adapter_config.json").write_text(
        json.dumps(asdict(config)), encoding="utf-8"
    )
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")

    router = SparseLikelihoodRouter(config)
    records = []
    contexts = np.eye(3, dtype=np.float32)
    for step, context in enumerate(contexts):
        decision = router.route(context, None, step)
        records.append(
            {
                "step": step,
                "env_index": 0,
                "adapter_ids": list(decision.adapter_ids),
                "weights": list(decision.weights),
                "event": decision.event,
                "confidence": decision.confidence,
            }
        )
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    (adapter_dir / "state.json").write_text(
        json.dumps(
            {
                "version": 1,
                "config": asdict(config),
                "routers": [router.state_dict()],
            }
        ),
        encoding="utf-8",
    )
    replay_dir = run_dir / "replay"
    replay_dir.mkdir()
    (replay_dir / "state.json").write_text(
        json.dumps(
            {
                "version": 2,
                "max_attempts": 32,
                "accepted_samples": 20,
                "rejected_samples": 3,
                "rejection_reasons": {
                    "cross_boundary": 3, "mixed_regime": 3
                },
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_adapter_run_produces_gate_five_report(tmp_path: Path) -> None:
    output = tmp_path / "gate.md"
    write_adapter_gate_report([make_run(tmp_path)], output)

    text = output.read_text(encoding="utf-8")
    assert "Gate 5" in text
    assert "dmc_cartpole_swingup" in text
    assert "| 3 | 2 | 0 | 1 | 20 | 3 | 3 | 3 |" in text
    assert "PASS" in text


def test_adapter_report_rejects_oracle_metadata(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "adapter" / "events.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["oracle_regime_id"] = 1
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="oracle metadata"):
        write_adapter_gate_report([run_dir], tmp_path / "gate.md")


def test_adapter_report_requires_capacity_merge(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "adapter" / "events.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if '"merge"' not in line
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="merge event"):
        write_adapter_gate_report([run_dir], tmp_path / "gate.md")


def test_adapter_report_requires_boundary_rejection_evidence(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path)
    path = run_dir / "replay" / "state.json"
    state = json.loads(path.read_text())
    state["rejection_reasons"]["mixed_regime"] = 0
    path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(ValueError, match="replay boundary audit"):
        write_adapter_gate_report([run_dir], tmp_path / "gate.md")
