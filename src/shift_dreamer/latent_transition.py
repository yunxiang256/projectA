"""Strict oracle-free artifacts for frozen latent transition probes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = frozenset(
    {"step", "reset", "posterior", "action", "prior_next", "posterior_next"}
)
OPTIONAL_KEYS = frozenset({"reward_error", "continuation_error"})
FORBIDDEN_TERMS = ("oracle", "schedule", "regime", "factor", "label")


@dataclass(frozen=True)
class LatentTransitionRecord:
    step: int
    posterior: tuple[float, ...]
    action: tuple[float, ...]
    prior_next: tuple[float, ...]
    posterior_next: tuple[float, ...]
    reward_error: float | None = None
    continuation_error: float | None = None


class LatentTransitionWriter:
    """Append validated latent records to an oracle-free JSONL artifact."""

    def __init__(self, path: Path, *, overwrite: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            self.path.write_text("", encoding="utf-8")
        else:
            self.path.touch(exist_ok=False)
        self._previous_step: int | None = None
        self._closed = False

    def write(self, record: LatentTransitionRecord) -> None:
        if self._closed:
            raise RuntimeError("latent transition writer is closed")
        parsed = _parse(
            {
                "step": record.step,
                "reset": False,
                "posterior": list(record.posterior),
                "action": list(record.action),
                "prior_next": list(record.prior_next),
                "posterior_next": list(record.posterior_next),
                **(
                    {"reward_error": record.reward_error}
                    if record.reward_error is not None
                    else {}
                ),
                **(
                    {"continuation_error": record.continuation_error}
                    if record.continuation_error is not None
                    else {}
                ),
            },
            self._previous_step,
        )
        payload = {
            "step": parsed.step,
            "reset": False,
            "posterior": list(parsed.posterior),
            "action": list(parsed.action),
            "prior_next": list(parsed.prior_next),
            "posterior_next": list(parsed.posterior_next),
        }
        if parsed.reward_error is not None:
            payload["reward_error"] = parsed.reward_error
        if parsed.continuation_error is not None:
            payload["continuation_error"] = parsed.continuation_error
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
            stream.write("\n")
        self._previous_step = parsed.step

    def close(self) -> None:
        self._closed = True


def _vector(value: object, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    if any(
        not isinstance(item, int | float) or isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{label} must contain finite values")
    vector = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in vector):
        raise ValueError(f"{label} must contain finite values")
    return vector


def _scalar(value: object, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    if not isinstance(value, int | float):
        raise ValueError(f"{label} must be finite")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{label} must be finite")
    return scalar


def _parse(value: object, previous_step: int | None) -> LatentTransitionRecord:
    if not isinstance(value, dict):
        raise ValueError("latent transition record schema")
    encoded = json.dumps(value, sort_keys=True).lower()
    if any(term in encoded for term in FORBIDDEN_TERMS):
        raise ValueError("latent transition record contains forbidden metadata")
    keys = set(value)
    if not REQUIRED_KEYS.issubset(keys) or not keys.issubset(
        REQUIRED_KEYS | OPTIONAL_KEYS
    ):
        raise ValueError("latent transition record schema")
    step = value["step"]
    if type(step) is not int or step < 0:
        raise ValueError("latent transition step must be a non-negative integer")
    if previous_step is not None and step <= previous_step:
        raise ValueError("latent transition steps must be strictly monotonic")
    if value["reset"] is not False:
        raise ValueError("latent transition records must not be reset records")
    posterior = _vector(value["posterior"], "posterior")
    prior_next = _vector(value["prior_next"], "prior_next")
    posterior_next = _vector(value["posterior_next"], "posterior_next")
    if len(posterior) != len(prior_next) or len(posterior) != len(posterior_next):
        raise ValueError("latent feature dimensions must match")
    return LatentTransitionRecord(
        step=step,
        posterior=posterior,
        action=_vector(value["action"], "action"),
        prior_next=prior_next,
        posterior_next=posterior_next,
        reward_error=_scalar(value.get("reward_error"), "reward_error"),
        continuation_error=_scalar(
            value.get("continuation_error"), "continuation_error"
        ),
    )


def load_latent_records(path: Path) -> tuple[LatentTransitionRecord, ...]:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"latent transition artifact missing or empty: {path}")
    records: list[LatentTransitionRecord] = []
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
                f"invalid latent transition record at line {line_number}: {error}"
            ) from error
        records.append(record)
        previous_step = record.step
    if not records:
        raise ValueError(f"latent transition artifact missing or empty: {path}")
    return tuple(records)


def transition_residual(
    record: LatentTransitionRecord | dict[str, Any],
) -> tuple[float, ...]:
    parsed = _parse(record, None) if isinstance(record, dict) else record
    residual = np.asarray(parsed.posterior_next) - np.asarray(parsed.prior_next)
    if not np.isfinite(residual).all():
        raise ValueError("latent transition residual must be finite")
    return tuple(float(value) for value in residual)
