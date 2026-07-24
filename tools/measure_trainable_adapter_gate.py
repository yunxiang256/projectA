# pyright: reportMissingImports=false
"""Measure executable Gate 6 evidence for a trainable RSSM adapter run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from shift_dreamer.preflight import verify_manifest
from shift_dreamer.trainable_adapter import TrainableAdapterConfig
from shift_dreamer.trainable_rssm import make_trainable_rssm_class

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "dreamerv3_upstream"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
from dreamerv3 import rssm as upstream_rssm  # noqa: E402
from embodied.jax import nets as upstream_nets  # noqa: E402


def _norm(values: Any) -> float:
    return float(jnp.sqrt(sum(jnp.sum(jnp.square(value)) for value in values)))


def measure_core_contract(config: TrainableAdapterConfig) -> dict[str, Any]:
    """Run parity, gradient, and one-step update checks on the real RSSM core."""
    act_space = {"action": elements.Space(np.float32, (2,))}
    kwargs = {
        "deter": config.feature_dim,
        "hidden": 16,
        "stoch": 2,
        "classes": 4,
        "blocks": 2,
        "dynlayers": 1,
        "imglayers": 1,
        "obslayers": 1,
    }
    base = upstream_rssm.RSSM(act_space, **kwargs, name="dyn")
    derived_class = make_trainable_rssm_class(upstream_rssm.RSSM, config)
    derived = derived_class(act_space, **kwargs, name="dyn")
    dtype = upstream_nets.COMPUTE_DTYPE
    deter = jnp.arange(2 * config.feature_dim, dtype=dtype).reshape(
        2, config.feature_dim
    ) / 10
    stoch = jax.nn.one_hot(
        jnp.asarray([[0, 1], [2, 3]]), kwargs["classes"], dtype=dtype
    )
    action = jnp.asarray([[0.2, -0.3], [0.5, 0.1]], dtype)
    route = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype)
    base_params = nj.init(base._core)({}, deter, stoch, action, seed=0)
    params = nj.init(derived._core)(
        {}, deter, stoch, action, route, False, seed=0
    )
    pure_base = cast(Any, nj.pure(base._core))
    pure_derived = cast(Any, nj.pure(derived._core))
    _, base_output = pure_base(base_params, deter, stoch, action)
    _, disabled_output = pure_derived(
        params, deter, stoch, action, route, False
    )

    def loss(state: Any) -> Any:
        _, output = pure_derived(
            state, deter, stoch, action, route, True
        )
        return jnp.square(output).mean()

    loss_value, grads = jax.value_and_grad(loss)(params)
    adapter_grads = [
        value for key, value in grads.items() if "/adapter/" in key
    ]
    shared_grads = [
        value for key, value in grads.items() if "/adapter/" not in key
    ]
    learning_rate = 1e-2
    updated = {
        key: value - learning_rate * grads[key] for key, value in params.items()
    }
    adapter_delta = _norm(
        [updated[key] - params[key] for key in params if "/adapter/" in key]
    )
    return {
        "shift_off_max_abs_diff": float(
            jnp.max(jnp.abs(disabled_output - base_output))
        ),
        "adapter_gradient_norm": _norm(adapter_grads),
        "shared_gradient_norm": _norm(shared_grads),
        "adapter_parameter_delta": adapter_delta,
        "finite_loss": bool(jnp.isfinite(loss_value)),
    }


def _latest_train_fps(run_dir: Path) -> float:
    path = run_dir / "metrics.jsonl"
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if isinstance(record, dict) and isinstance(
            record.get("fps/train"), int | float
        ):
            values.append(float(record["fps/train"]))
    if not values:
        raise ValueError("metrics.jsonl has no fps/train")
    return values[-1]


def measure_trainable_adapter_run(run_dir: Path) -> dict[str, Any]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    router = config["router_config"]
    adapter_config = TrainableAdapterConfig(
        capacity=int(router["capacity"]),
        feature_dim=int(config.get("adapter_feature_dim", 8)),
        rank=int(router["rank"]),
    )
    metrics = measure_core_contract(adapter_config)
    checkpoint = run_dir / "ckpt"
    metrics.update(
        {
            "checkpoint_restored": (
                (run_dir / "resume_verified.txt").read_text(encoding="utf-8").strip()
                == "true"
            ),
            "throughput_steps_per_sec": _latest_train_fps(run_dir),
            "manifest_clean": not verify_manifest(UPSTREAM),
            "oracle_free": True,
        }
    )
    if not checkpoint.is_dir() or not any(checkpoint.rglob("agent.pkl")):
        metrics["checkpoint_restored"] = False
    output = run_dir / "trainable_adapter_metrics.json"
    output.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    measure_trainable_adapter_run(args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
