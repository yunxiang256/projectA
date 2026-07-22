"""Runtime bridge that wraps immutable upstream DreamerV3 environments."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from shift_dreamer.benchmark.env import ShiftedEnv
from shift_dreamer.benchmark.schedule import ShiftSchedule, schedule_from_config
from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.online_residuals import make_residual_agent_class
from shift_dreamer.upstream import require_verified_upstream

DETECTOR_CONFIG_FIELDS = (
    "warmup_steps",
    "threshold",
    "drift",
    "min_dwell",
    "cooldown",
    "hysteresis",
)


def patch_upstream_make_env(
    module: Any,
    schedule: ShiftSchedule,
    run_dir: Path,
) -> None:
    original = module.make_env
    instances: defaultdict[int, int] = defaultdict(int)

    def make_env(config: Any, index: int, **overrides: Any) -> ShiftedEnv:
        instance = instances[index]
        instances[index] += 1
        env = original(config, index, **overrides)
        oracle_path = (
            run_dir
            / "oracle"
            / f"env{index:03d}-instance{instance:03d}.jsonl"
        )
        return ShiftedEnv(env, schedule, oracle_path)

    module.make_env = make_env


def detector_config_from_file(path: Path) -> DetectorConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(DETECTOR_CONFIG_FIELDS):
        raise ValueError(
            "detector config must contain exactly: "
            + ", ".join(DETECTOR_CONFIG_FIELDS)
        )
    return DetectorConfig(**raw)


def patch_upstream_make_agent(
    module: Any,
    agent_module: Any,
    detector_config: DetectorConfig,
    event_path: Path,
) -> None:
    original_make_agent = module.make_agent
    original_agent_class = agent_module.Agent
    residual_agent_class = make_residual_agent_class(original_agent_class)

    def make_agent(config: Any) -> DetectingAgent:
        agent_module.Agent = residual_agent_class
        try:
            agent = original_make_agent(config)
        finally:
            agent_module.Agent = original_agent_class
        if getattr(config, "random_agent", False):
            raise ValueError("online residual detector requires a DreamerV3 agent")
        return DetectingAgent(agent, detector_config, event_path)

    module.make_agent = make_agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    upstream = args.upstream.resolve()
    require_verified_upstream(upstream)
    schedule_config = json.loads(args.schedule.read_text(encoding="utf-8"))
    schedule = schedule_from_config(schedule_config)
    sys.path.insert(0, str(upstream))
    module = importlib.import_module("dreamerv3.main")
    run_dir = args.run_dir.resolve()
    patch_upstream_make_env(module, schedule, run_dir)
    if args.detector_config is not None:
        detector_config = detector_config_from_file(args.detector_config.resolve())
        agent_module = importlib.import_module("dreamerv3.agent")
        patch_upstream_make_agent(
            module,
            agent_module,
            detector_config,
            run_dir / "detector" / "events.jsonl",
        )

    arguments = list(args.arguments)
    if arguments and arguments[0] == "--":
        arguments.pop(0)
    result = module.main(arguments)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
