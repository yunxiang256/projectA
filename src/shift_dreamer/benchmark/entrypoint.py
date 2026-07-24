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
from shift_dreamer.boundary_replay import BoundaryAwareReplay
from shift_dreamer.detecting_agent import DetectingAgent
from shift_dreamer.detector import DetectorConfig
from shift_dreamer.online_residuals import make_residual_agent_class
from shift_dreamer.router import RouterConfig
from shift_dreamer.shadow_reference import ShadowConfig
from shift_dreamer.shift_sensitive_agent import make_shift_sensitive_agent_class
from shift_dreamer.shift_sensitive_transition import ShiftSensitiveConfig
from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_agent import make_trainable_agent_class
from shift_dreamer.upstream import require_verified_upstream

LEGACY_DETECTOR_CONFIG_FIELDS = (
    "warmup_steps",
    "threshold",
    "drift",
    "min_dwell",
    "cooldown",
    "hysteresis",
    "min_zscore",
    "persistence",
    "two_sided",
)
EXPANDED_DETECTOR_CONFIG_FIELDS = LEGACY_DETECTOR_CONFIG_FIELDS + (
    "slow_enabled",
    "slow_window",
    "slow_threshold",
    "slow_drift",
    "slow_min_zscore",
    "slow_persistence",
)
SHADOW_CONFIG_FIELDS = (
    "enabled",
    "sync_interval",
    "freeze_probability",
    "rebaseline_dwell",
    "epsilon",
)
ROUTER_CONFIG_FIELDS = (
    "capacity",
    "top_k",
    "context_dim",
    "rank",
    "novelty_threshold",
    "temperature",
)
LEGACY_SHIFT_SENSITIVE_CONFIG_FIELDS = (
    "enabled",
    "transition_weight",
    "delta_weight",
    "hidden_dim",
    "rank",
)
SHIFT_SENSITIVE_CONFIG_FIELDS = LEGACY_SHIFT_SENSITIVE_CONFIG_FIELDS + (
    "physics_weight",
    "multi_step_weight",
    "horizons",
    "normalization_epsilon",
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
            run_dir / "oracle" / f"env{index:03d}-instance{instance:03d}.jsonl"
        )
        trajectory_path = (
            run_dir / "trajectory" / f"env{index:03d}-instance{instance:03d}.jsonl"
        )
        return ShiftedEnv(env, schedule, oracle_path, trajectory_path)

    module.make_env = make_env


def detector_config_from_file(path: Path) -> DetectorConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) not in (
        set(LEGACY_DETECTOR_CONFIG_FIELDS),
        set(EXPANDED_DETECTOR_CONFIG_FIELDS),
    ):
        raise ValueError(
            "detector config must contain exactly the legacy or expanded fields"
        )
    return DetectorConfig(**raw)


def shadow_config_from_file(path: Path) -> ShadowConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(SHADOW_CONFIG_FIELDS):
        raise ValueError(
            "shadow config must contain exactly: " + ", ".join(SHADOW_CONFIG_FIELDS)
        )
    return ShadowConfig(**raw)


def router_config_from_file(path: Path) -> RouterConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(ROUTER_CONFIG_FIELDS):
        raise ValueError(
            "adapter config must contain exactly: " + ", ".join(ROUTER_CONFIG_FIELDS)
        )
    config = RouterConfig(**raw)
    if config.top_k > 2:
        raise ValueError("runtime adapter top_k must be at most two")
    return config


def shift_sensitive_config_from_file(path: Path) -> ShiftSensitiveConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("shift-sensitive config must be an object")
    fields = set(raw)
    if fields == set(LEGACY_SHIFT_SENSITIVE_CONFIG_FIELDS):
        return ShiftSensitiveConfig(**raw)
    if fields != set(SHIFT_SENSITIVE_CONFIG_FIELDS):
        raise ValueError(
            "shift-sensitive config must contain exactly the legacy or extended fields"
        )
    return ShiftSensitiveConfig(
        **{
            **raw,
            "horizons": tuple(raw["horizons"]),
        }
    )


def patch_upstream_make_replay(
    module: Any,
    max_attempts: int = 32,
    artifact_path: Path | None = None,
) -> None:
    original_make_replay = module.make_replay

    def make_replay(config: Any, folder: str, mode: str = "train") -> Any:
        try:
            replay = original_make_replay(config, folder, mode)
        except Exception:
            module.make_replay = original_make_replay
            raise
        if mode != "train":
            return replay
        return BoundaryAwareReplay(
            replay,
            max_attempts=max_attempts,
            artifact_path=artifact_path,
        )

    module.make_replay = make_replay


def patch_upstream_make_agent(
    module: Any,
    agent_module: Any,
    detector_config: DetectorConfig,
    event_path: Path,
    router_config: RouterConfig | None = None,
    adapter_dir: Path | None = None,
    trainable_adapters: bool = False,
    adapter_config: TrainableAdapterConfig | None = None,
    shadow_config: ShadowConfig | None = None,
    latent_artifact_dir: Path | None = None,
    distributional_latent_artifact_dir: Path | None = None,
    shift_sensitive_config: ShiftSensitiveConfig | None = None,
) -> None:
    original_make_agent = module.make_agent
    original_agent_class = agent_module.Agent
    residual_agent_class = make_residual_agent_class(
        original_agent_class,
        include_adapter_spaces=router_config is not None,
        adapter_capacity=router_config.capacity if router_config else 8,
        latent_enabled=latent_artifact_dir is not None,
        distributional_latent_enabled=(
            distributional_latent_artifact_dir is not None
        ),
    )

    def make_agent(config: Any) -> DetectingAgent:
        selected_class = residual_agent_class
        if trainable_adapters:
            if router_config is None:
                raise ValueError("trainable adapters require adapter config")
            agent_config = getattr(config, "agent", config)
            dyn_config = agent_config.dyn[agent_config.dyn.typ]
            trainable_config = adapter_config or TrainableAdapterConfig(
                capacity=router_config.capacity,
                feature_dim=int(dyn_config["deter"]),
                rank=router_config.rank,
            )
            rssm_module = importlib.import_module("dreamerv3.rssm")
            selected_class = make_trainable_agent_class(
                residual_agent_class, rssm_module, trainable_config
            )
        if shift_sensitive_config is not None and shift_sensitive_config.enabled:
            selected_class = make_shift_sensitive_agent_class(
                selected_class, shift_sensitive_config
            )
        agent_module.Agent = selected_class
        try:
            agent = original_make_agent(config)
        finally:
            agent_module.Agent = original_agent_class
        if getattr(config, "random_agent", False):
            raise ValueError("online residual detector requires a DreamerV3 agent")
        return DetectingAgent(
            agent,
            detector_config,
            event_path,
            router_config=router_config,
            adapter_dir=adapter_dir,
            trainable_adapters=trainable_adapters,
            shadow_config=shadow_config,
            latent_artifact_dir=latent_artifact_dir,
            distributional_latent_artifact_dir=distributional_latent_artifact_dir,
        )

    module.make_agent = make_agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--shadow-config", type=Path)
    parser.add_argument("--latent-artifact-dir", type=Path)
    parser.add_argument("--distributional-latent-artifact-dir", type=Path)
    parser.add_argument("--shift-sensitive-config", type=Path)
    parser.add_argument("--adapter-config", type=Path)
    parser.add_argument("--trainable-adapters", action="store_true")
    parser.add_argument("--boundary-replay", action="store_true")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if (args.adapter_config is not None or args.boundary_replay) and (
        args.detector_config is None
    ):
        parser.error("adapters and boundary replay require --detector-config")
    if args.trainable_adapters and args.adapter_config is None:
        parser.error("trainable adapters require --adapter-config")
    if args.shadow_config is not None and args.detector_config is None:
        parser.error("shadow reference requires --detector-config")
    if args.latent_artifact_dir is not None and args.detector_config is None:
        parser.error("latent artifact export requires --detector-config")
    if (
        args.distributional_latent_artifact_dir is not None
        and args.detector_config is None
    ):
        parser.error(
            "distributional latent artifact export requires --detector-config"
        )
    if args.shift_sensitive_config is not None and args.detector_config is None:
        parser.error("shift-sensitive config requires --detector-config")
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
        shift_sensitive_config = (
            shift_sensitive_config_from_file(args.shift_sensitive_config.resolve())
            if args.shift_sensitive_config is not None
            else None
        )
        shadow_config = (
            shadow_config_from_file(args.shadow_config.resolve())
            if args.shadow_config is not None
            else None
        )
        router_config = (
            router_config_from_file(args.adapter_config.resolve())
            if args.adapter_config is not None
            else None
        )
        agent_module = importlib.import_module("dreamerv3.agent")
        patch_upstream_make_agent(
            module,
            agent_module,
            detector_config,
            run_dir / "detector" / "events.jsonl",
            router_config=router_config,
            adapter_dir=run_dir / "adapter" if router_config is not None else None,
            trainable_adapters=args.trainable_adapters,
            shadow_config=shadow_config,
            latent_artifact_dir=(
                args.latent_artifact_dir.resolve()
                if args.latent_artifact_dir is not None
                else None
            ),
            distributional_latent_artifact_dir=(
                args.distributional_latent_artifact_dir.resolve()
                if args.distributional_latent_artifact_dir is not None
                else None
            ),
            shift_sensitive_config=shift_sensitive_config,
        )
        if args.boundary_replay:
            patch_upstream_make_replay(
                module, artifact_path=run_dir / "replay" / "state.json"
            )

    arguments = list(args.arguments)
    if arguments and arguments[0] == "--":
        arguments.pop(0)
    result = module.main(arguments)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
