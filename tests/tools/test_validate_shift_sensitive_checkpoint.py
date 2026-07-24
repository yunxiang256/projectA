import hashlib
import json
from pathlib import Path

import pytest

from shift_dreamer.latent_transition import (
    LatentTransitionRecord,
    LatentTransitionWriter,
)
from tools.validate_shift_sensitive_checkpoint import validate_checkpoint_artifact


def _prepare_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "agent.pkl").write_bytes(b"checkpoint")
    (run_dir / "exit_code.txt").write_text("0\n", encoding="utf-8")
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    (run_dir / "config.json").write_text(
        json.dumps({"upstream": str(upstream)}), encoding="utf-8"
    )
    artifacts = tmp_path / "latent"
    writer = LatentTransitionWriter(artifacts / "env000-instance000.jsonl")
    for step in (0, 1):
        writer.write(
            LatentTransitionRecord(
                step=step,
                posterior=(0.1, 0.2),
                action=(0.3,),
                prior_next=(0.4, 0.5),
                posterior_next=(0.7, 0.3),
                reward_error=0.2,
            )
        )
    writer.close()
    return run_dir, artifacts, upstream


def test_validator_returns_checkpoint_and_latent_hashes(
    tmp_path: Path, monkeypatch
) -> None:
    run_dir, artifacts, _ = _prepare_run(tmp_path)
    monkeypatch.setattr(
        "tools.validate_shift_sensitive_checkpoint.require_verified_upstream",
        lambda _path: None,
    )

    result = validate_checkpoint_artifact(run_dir, artifacts)

    artifact_path = artifacts / "env000-instance000.jsonl"
    assert result["exit_code"] == 0
    assert result["artifact_count"] == 1
    assert result["record_count"] == 2
    assert result["vector_dimensions"] == {
        "posterior": 2,
        "action": 1,
        "prior_next": 2,
        "posterior_next": 2,
    }
    assert result["artifact_sha256"] == {
        artifact_path.name: hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    }
    assert result["checkpoint_sha256"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda run, _art: (run / "exit_code.txt").write_text("1\n"), "exit code"),
        (lambda run, _art: (run / "ckpt" / "agent.pkl").unlink(), "checkpoint"),
        (lambda _run, art: (art / "env000-instance000.jsonl").write_text(""), "empty"),
    ],
)
def test_validator_fails_closed_for_missing_or_failed_artifacts(
    tmp_path: Path, monkeypatch, mutation, message: str
) -> None:
    run_dir, artifacts, _ = _prepare_run(tmp_path)
    mutation(run_dir, artifacts)
    monkeypatch.setattr(
        "tools.validate_shift_sensitive_checkpoint.require_verified_upstream",
        lambda _path: None,
    )

    with pytest.raises(ValueError, match=message):
        validate_checkpoint_artifact(run_dir, artifacts)



def test_validator_accepts_eval_run_referencing_frozen_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    source_run, artifacts, upstream = _prepare_run(tmp_path)
    eval_run = tmp_path / "eval"
    eval_run.mkdir()
    (eval_run / "exit_code.txt").write_text("0\n", encoding="utf-8")
    (eval_run / "config.json").write_text(
        json.dumps(
            {
                "from_checkpoint": str(source_run / "ckpt"),
                "upstream": str(upstream),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "tools.validate_shift_sensitive_checkpoint.require_verified_upstream",
        lambda _path: None,
    )

    result = validate_checkpoint_artifact(eval_run, artifacts)

    assert result["checkpoint"] == str((source_run / "ckpt").resolve())
    assert result["checkpoint_sha256"]


def test_validator_propagates_upstream_immutability_failure(
    tmp_path: Path, monkeypatch
) -> None:
    run_dir, artifacts, _ = _prepare_run(tmp_path)

    def reject(_path: Path) -> None:
        raise RuntimeError("upstream verification failed")

    monkeypatch.setattr(
        "tools.validate_shift_sensitive_checkpoint.require_verified_upstream", reject
    )
    with pytest.raises(RuntimeError, match="upstream verification failed"):
        validate_checkpoint_artifact(run_dir, artifacts)
