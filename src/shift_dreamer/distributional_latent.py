"""Strict oracle-free artifacts for distributional RSSM transitions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "step",
        "reset",
        "posterior_deter",
        "action",
        "prior_deter_next",
        "posterior_deter_next",
        "prior_logits_next",
        "posterior_logits_next",
    }
)
OPTIONAL_KEYS = frozenset(
    {"physics_error", "reward_error", "continuation_error"}
)
FORBIDDEN_TERMS = ("oracle", "schedule", "regime", "factor", "label", "shift")


@dataclass(frozen=True)
class DistributionalLatentRecord:
    step: int
    posterior_deter: tuple[float, ...]
    action: tuple[float, ...]
    prior_deter_next: tuple[float, ...]
    posterior_deter_next: tuple[float, ...]
    prior_logits_next: tuple[tuple[float, ...], ...]
    posterior_logits_next: tuple[tuple[float, ...], ...]
    schema_version: int = 2
    physics_error: float | None = None
    reward_error: float | None = None
    continuation_error: float | None = None


def _vector(value: object, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    if any(
        not isinstance(item, int | float) or isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{name} must contain finite values")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def _logit_matrix(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty matrix")
    rows = tuple(_vector(row, name) for row in value)
    width = len(rows[0])
    if width < 2 or any(len(row) != width for row in rows):
        raise ValueError(f"{name} dimensions must match and contain classes")
    return rows


def _scalar(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _parse(value: object, previous_step: int | None) -> DistributionalLatentRecord:
    if not isinstance(value, dict):
        raise ValueError("distributional latent record schema")
    encoded = json.dumps(value, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_TERMS):
        raise ValueError("distributional latent record contains forbidden metadata")
    keys = set(value)
    if not REQUIRED_KEYS.issubset(keys) or not keys.issubset(
        REQUIRED_KEYS | OPTIONAL_KEYS
    ):
        raise ValueError("distributional latent record schema")
    if value["schema_version"] != 2:
        raise ValueError("distributional latent schema_version must be 2")
    step = value["step"]
    if type(step) is not int or step < 0:
        raise ValueError("distributional latent step must be non-negative")
    if previous_step is not None and step <= previous_step:
        raise ValueError("distributional latent steps must be strictly monotonic")
    if value["reset"] is not False:
        raise ValueError("distributional latent records must not be reset records")
    posterior_deter = _vector(value["posterior_deter"], "posterior_deter")
    prior_deter_next = _vector(value["prior_deter_next"], "prior_deter_next")
    posterior_deter_next = _vector(
        value["posterior_deter_next"], "posterior_deter_next"
    )
    if not (
        len(posterior_deter)
        == len(prior_deter_next)
        == len(posterior_deter_next)
    ):
        raise ValueError("deterministic latent dimensions must match")
    prior_logits_next = _logit_matrix(
        value["prior_logits_next"], "prior_logits_next"
    )
    posterior_logits_next = _logit_matrix(
        value["posterior_logits_next"], "posterior_logits_next"
    )
    if (
        len(prior_logits_next) != len(posterior_logits_next)
        or len(prior_logits_next[0]) != len(posterior_logits_next[0])
    ):
        raise ValueError("logit dimensions must match")
    return DistributionalLatentRecord(
        schema_version=2,
        step=step,
        posterior_deter=posterior_deter,
        action=_vector(value["action"], "action"),
        prior_deter_next=prior_deter_next,
        posterior_deter_next=posterior_deter_next,
        prior_logits_next=prior_logits_next,
        posterior_logits_next=posterior_logits_next,
        physics_error=_scalar(value.get("physics_error"), "physics_error"),
        reward_error=_scalar(value.get("reward_error"), "reward_error"),
        continuation_error=_scalar(
            value.get("continuation_error"), "continuation_error"
        ),
    )


class DistributionalLatentWriter:
    """Append validated distributional latent records to JSONL."""

    def __init__(self, path: Path, *, overwrite: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            self.path.write_text("", encoding="utf-8")
        else:
            self.path.touch(exist_ok=False)
        self._previous_step: int | None = None
        self._closed = False

    def write(self, record: DistributionalLatentRecord) -> None:
        if self._closed:
            raise RuntimeError("distributional latent writer is closed")
        payload: dict[str, object] = {
            "schema_version": 2,
            "step": record.step,
            "reset": False,
            "posterior_deter": list(record.posterior_deter),
            "action": list(record.action),
            "prior_deter_next": list(record.prior_deter_next),
            "posterior_deter_next": list(record.posterior_deter_next),
            "prior_logits_next": [list(row) for row in record.prior_logits_next],
            "posterior_logits_next": [
                list(row) for row in record.posterior_logits_next
            ],
        }
        for name in ("physics_error", "reward_error", "continuation_error"):
            value = getattr(record, name)
            if value is not None:
                payload[name] = value
        parsed = _parse(payload, self._previous_step)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
            stream.write("\n")
        self._previous_step = parsed.step

    def close(self) -> None:
        self._closed = True


def load_distributional_records(
    path: Path,
) -> tuple[DistributionalLatentRecord, ...]:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"distributional latent artifact missing or empty: {path}")
    records: list[DistributionalLatentRecord] = []
    previous_step: int | None = None
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            continue
        try:
            record = _parse(json.loads(line), previous_step)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid distributional latent record at line {line_number}: {error}"
            ) from error
        records.append(record)
        previous_step = record.step
    if not records:
        raise ValueError(f"distributional latent artifact missing or empty: {path}")
    return tuple(records)


def flatten_logits(logits: object) -> tuple[float, ...]:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim < 2 or array.shape[-1] < 2:
        raise ValueError("logits must contain factors and classes")
    if not np.isfinite(array).all():
        raise ValueError("logits must contain finite values")
    return tuple(float(value) for value in array.reshape(-1))


def categorical_js_divergence(
    prior_logits: object, posterior_logits: object
) -> float:
    prior = np.asarray(prior_logits, dtype=np.float64)
    posterior = np.asarray(posterior_logits, dtype=np.float64)
    if prior.ndim != 2 or posterior.shape != prior.shape or prior.shape[-1] < 2:
        raise ValueError("logit dimensions must match")
    if not np.isfinite(prior).all() or not np.isfinite(posterior).all():
        raise ValueError("logits must contain finite values")

    def softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - values.max(axis=-1, keepdims=True)
        exponent = np.exp(shifted)
        return exponent / exponent.sum(axis=-1, keepdims=True)

    p = softmax(prior)
    q = softmax(posterior)
    midpoint = 0.5 * (p + q)
    eps = np.finfo(np.float64).tiny
    divergence = 0.5 * (
        np.sum(p * np.log(np.maximum(p, eps) / np.maximum(midpoint, eps)), axis=-1)
        + np.sum(
            q * np.log(np.maximum(q, eps) / np.maximum(midpoint, eps)), axis=-1
        )
    )
    return float(np.mean(divergence))
