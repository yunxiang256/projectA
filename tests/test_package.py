import tomllib
from pathlib import Path

import shift_dreamer


def test_package_metadata_targets_python_311() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert Path(".python-version").read_text(encoding="utf-8").strip() == "3.11"
    assert project["project"]["requires-python"] == ">=3.11,<3.12"
    assert shift_dreamer.__version__ == "0.1.0"


def test_server_environment_is_conda_cuda_profile() -> None:
    text = Path("environments/server-cu12.yml").read_text(encoding="utf-8")
    assert "name: shift-dreamer" in text
    assert "python=3.11" in text
    assert "requirements/dreamerv3-cu12.txt" in text
