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
from shift_dreamer.upstream import require_verified_upstream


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    upstream = args.upstream.resolve()
    require_verified_upstream(upstream)
    schedule_config = json.loads(args.schedule.read_text(encoding="utf-8"))
    schedule = schedule_from_config(schedule_config)
    sys.path.insert(0, str(upstream))
    module = importlib.import_module("dreamerv3.main")
    patch_upstream_make_env(module, schedule, args.run_dir.resolve())

    arguments = list(args.arguments)
    if arguments and arguments[0] == "--":
        arguments.pop(0)
    result = module.main(arguments)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
