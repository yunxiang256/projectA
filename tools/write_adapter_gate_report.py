"""Generate an evidence-only Gate 5 adapter and replay report."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from shift_dreamer.router import RouterConfig, SparseLikelihoodRouter

EVENT_KEYS = {
    "step",
    "env_index",
    "adapter_ids",
    "weights",
    "event",
    "confidence",
}
FORBIDDEN_ORACLE_TERMS = ("oracle", "factor", "scale", "schedule")
EVENT_SCHEMAS = {
    "allocate": {"event", "adapter_id", "reason"},
    "reuse": {"event", "adapter_id", "reason"},
    "merge": {"event", "target", "source", "reason"},
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"artifact missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"artifact is not an object: {path}")
    return value


def _reject_oracle(data: object, run_dir: Path) -> None:
    encoded = json.dumps(data, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_ORACLE_TERMS):
        raise ValueError(f"oracle metadata in adapter artifacts: {run_dir}")


def _finite(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _adapter_state(
    run_dir: Path,
    config: RouterConfig,
    last_steps: dict[int, int],
) -> dict[str, Any]:
    state = _load_json(run_dir / "adapter" / "state.json")
    _reject_oracle(state, run_dir)
    if set(state) != {"version", "config", "routers"}:
        raise ValueError(f"adapter state schema mismatch: {run_dir}")
    if state["version"] != 1 or state["config"] != config.__dict__:
        raise ValueError(f"adapter state configuration mismatch: {run_dir}")
    routers = state["routers"]
    if not isinstance(routers, list) or not routers:
        raise ValueError(f"adapter router state missing: {run_dir}")
    if any(env_index >= len(routers) for env_index in last_steps):
        raise ValueError(f"adapter router state batch mismatch: {run_dir}")
    for env_index, raw_router in enumerate(routers):
        if not isinstance(raw_router, dict):
            raise ValueError(f"adapter router state schema mismatch: {run_dir}")
        router = SparseLikelihoodRouter(config)
        router.load_state_dict(raw_router)
        if (
            env_index in last_steps
            and int(router.bank.last_used.max()) != last_steps[env_index]
        ):
            raise ValueError(f"adapter state is stale: {run_dir}")
    return state


def _adapter_events(run_dir: Path, config: RouterConfig) -> dict[str, Any]:
    path = run_dir / "adapter" / "events.jsonl"
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"adapter route event log missing: {run_dir}")
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    _reject_oracle(events, run_dir)
    previous: dict[int, int] = {}
    counts = {"allocate": 0, "reuse": 0, "merge": 0}
    for record in events:
        if not isinstance(record, dict) or set(record) != EVENT_KEYS:
            raise ValueError(f"adapter route event schema mismatch: {run_dir}")
        step = record["step"]
        env_index = record["env_index"]
        if (
            type(step) is not int
            or step < 0
            or type(env_index) is not int
            or env_index < 0
            or (env_index in previous and step <= previous[env_index])
        ):
            raise ValueError(f"adapter route steps are not monotonic: {run_dir}")
        previous[env_index] = step
        adapter_ids = record["adapter_ids"]
        weights = record["weights"]
        if (
            not isinstance(adapter_ids, list)
            or len(adapter_ids) != config.top_k
            or not all(type(value) is int for value in adapter_ids)
            or not all(-1 <= value < config.capacity for value in adapter_ids)
            or not isinstance(weights, list)
            or len(weights) != config.top_k
            or not all(_finite(value) and float(value) >= 0 for value in weights)
            or not math.isclose(sum(float(value) for value in weights), 1.0)
            or not _finite(record["confidence"])
        ):
            raise ValueError(f"adapter route values are invalid: {run_dir}")
        event = record["event"]
        if not isinstance(event, dict):
            raise ValueError(f"adapter route event schema mismatch: {run_dir}")
        kind = event.get("event")
        if kind not in EVENT_SCHEMAS or set(event) != EVENT_SCHEMAS[kind]:
            raise ValueError(f"adapter capacity event schema mismatch: {run_dir}")
        counts[kind] += 1
    if counts["merge"] == 0:
        raise ValueError(f"adapter merge event missing: {run_dir}")
    return {"routes": len(events), "last_steps": previous, **counts}


def _replay_state(run_dir: Path) -> dict[str, Any]:
    state = _load_json(run_dir / "replay" / "state.json")
    _reject_oracle(state, run_dir)
    expected = {
        "version", "max_attempts", "accepted_samples", "rejected_samples",
        "rejection_reasons",
    }
    if set(state) != expected:
        raise ValueError(f"replay state schema mismatch: {run_dir}")
    reasons = state["rejection_reasons"]
    if (
        state["version"] != 2
        or type(state["max_attempts"]) is not int
        or state["max_attempts"] <= 0
        or type(state["accepted_samples"]) is not int
        or state["accepted_samples"] <= 0
        or type(state["rejected_samples"]) is not int
        or state["rejected_samples"] <= 0
        or not isinstance(reasons, dict)
        or set(reasons) != {"cross_boundary", "mixed_regime"}
        or any(type(value) is not int or value <= 0 for value in reasons.values())
        or any(value > state["rejected_samples"] for value in reasons.values())
    ):
        raise ValueError(f"replay boundary audit is invalid: {run_dir}")
    return state


def _run_evidence(run_dir: Path) -> dict[str, Any]:
    if (run_dir / "exit_code.txt").read_text(encoding="utf-8").strip() != "0":
        raise ValueError(f"run did not exit successfully: {run_dir}")
    checkpoint = run_dir / "ckpt"
    has_checkpoint = checkpoint.is_dir() and any(
        path.is_file() for path in checkpoint.rglob("*")
    )
    if not has_checkpoint:
        raise ValueError(f"checkpoint missing: {run_dir}")
    identity = _load_json(run_dir / "identity.json")
    run_config = _load_json(run_dir / "config.json")
    raw_router = _load_json(run_dir / "adapter_config.json")
    if (
        run_config.get("method") != "shift-dreamer-adapter-replay"
        or identity.get("method") != run_config.get("method")
        or identity.get("task") != run_config.get("task")
        or identity.get("seed") != run_config.get("seed")
        or run_config.get("boundary_replay") is not True
        or run_config.get("router_config") != raw_router
    ):
        raise ValueError(f"adapter run identity mismatch: {run_dir}")
    config = RouterConfig(**raw_router)
    if config.top_k > 2:
        raise ValueError(f"adapter runtime top_k mismatch: {run_dir}")
    events = _adapter_events(run_dir, config)
    last_steps = events.pop("last_steps")
    _adapter_state(run_dir, config, last_steps)
    replay = _replay_state(run_dir)
    return {
        "task": identity["task"],
        "seed": identity["seed"],
        "capacity": config.capacity,
        "top_k": config.top_k,
        "rank": config.rank,
        "accepted": replay["accepted_samples"],
        "rejected": replay["rejected_samples"],
        "cross_boundary": replay["rejection_reasons"]["cross_boundary"],
        "mixed_regime": replay["rejection_reasons"]["mixed_regime"],
        **events,
    }


def write_adapter_gate_report(run_dirs: list[Path], output: Path) -> None:
    if not run_dirs:
        raise ValueError("no adapter runs provided")
    evidence = [_run_evidence(path) for path in sorted(run_dirs)]
    rows = [
        f"| {item['task']} | {item['seed']} | {item['routes']} | "
        f"{item['allocate']} | {item['reuse']} | {item['merge']} | "
        f"{item['accepted']} | {item['rejected']} | "
        f"{item['cross_boundary']} | {item['mixed_regime']} | "
        f"{item['capacity']} | {item['top_k']} | "
        f"{item['rank']} | PASS |"
        for item in evidence
    ]
    text = "\n".join(
        [
            "# Gate 5: Adapter Routing and Boundary Replay",
            "",
            "| Task | Seed | Routes | Allocate | Reuse | Merge | "
            "Accepted samples | Rejected samples | Cross-boundary | "
            "Mixed-regime | Capacity | Top-k | Rank | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "Gate 5 result: PASS",
            "",
            "This gate validates runtime contracts and artifact integrity. "
            "It does not claim control-performance improvement.",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_adapter_gate_report(args.runs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
