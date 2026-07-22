import json
from pathlib import Path

import pytest

from shift_dreamer.experiments.identity import (
    RunIdentity,
    config_digest,
    reserve_run,
)


def test_config_digest_is_order_independent() -> None:
    left = {"seed": 0, "method": {"name": "dreamerv3", "size": "debug"}}
    right = {"method": {"size": "debug", "name": "dreamerv3"}, "seed": 0}
    assert config_digest(left) == config_digest(right)


def test_reserve_run_writes_identity_and_config(tmp_path: Path) -> None:
    config = {"method": "dreamerv3", "steps": 200}
    identity = RunIdentity(
        "dreamerv3", "dmc_cartpole_swingup", 0, config_digest(config)
    )

    run_dir = reserve_run(tmp_path, identity, config)

    assert run_dir.name == identity.slug
    assert json.loads((run_dir / "identity.json").read_text())["seed"] == 0
    assert json.loads((run_dir / "config.json").read_text()) == config


def test_duplicate_run_is_rejected(tmp_path: Path) -> None:
    config = {"method": "dreamerv3"}
    identity = RunIdentity("dreamerv3", "dummy", 0, config_digest(config))
    reserve_run(tmp_path, identity, config)
    with pytest.raises(FileExistsError, match="run already exists"):
        reserve_run(tmp_path, identity, config)
