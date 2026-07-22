# SHIFT-Dreamer Foundation and Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a reproducible, self-contained SHIFT-Dreamer foundation that ingests the provided DreamerV3 snapshot without modifying it, verifies provenance, validates local/server runtimes, runs the unchanged upstream baseline, and records immutable experiment identities and Gate 1 evidence.

**Architecture:** The original desktop snapshot remains read-only. A deterministic ingestion tool copies it into `third_party/dreamerv3_upstream`, writes a hash manifest, and makes the copied snapshot independently verifiable. SHIFT-Dreamer tooling lives under `src/shift_dreamer`; baseline execution is isolated in a subprocess and all runs are identified by a canonical configuration hash.

**Tech Stack:** Python 3.11, DreamerV3 3.3.1 snapshot, JAX 0.4.33, Ninjax, Elements, Embodied, NumPy <2, pytest 8.4.1, Ruff 0.12.5, Pyright 1.1.403, Conda, Git, PowerShell for dependency-free Windows checks, Bash for Linux GPU execution.

## Global Constraints

- Never write to `C:\Users\yunxiang\Desktop\dreamerv3-main`.
- Use Python `>=3.11,<3.12`; the current system Python 3.13.5 is not the project runtime.
- Use JAX `0.4.33`; do not install DreamerV3 or JAX locally, and install `jax[cuda12]==0.4.33` only in the Linux server Conda environment.
- Preserve the upstream MIT license, copyright notices, and source attribution.
- Do not invent a Git commit for the provided snapshot because it contains no `.git` metadata.
- Keep `third_party/dreamerv3_upstream` immutable after ingestion and verify it before every formal run.
- Store generated runs under `outputs/`, which remains ignored by Git.
- Tasks 1-4 must pass dependency-free local pytest and `python -m compileall`; once the server Conda environment exists, every commit must also pass Ruff and Pyright there.
- This plan implements only the foundation and baseline gate. Shift benchmarks, diagnosis, modular RSSM, reliable imagination, and final experiments receive separate plans after their prerequisite gates.

## Program Decomposition

The approved research program is implemented through six gated plans:

1. **Foundation and baseline**: this document; produces a verified upstream snapshot and reproducible baseline run.
2. **Shift benchmark**: deterministic DMC/Meta-World changes, hidden oracle stream, and shift metrics.
3. **Diagnosis**: residual extraction, Page-CUSUM, calibration, and detector theory experiments.
4. **Modular adaptation**: adapter bank, sparse router, boundary-aware replay, and checkpoint state.
5. **Reliable imagination**: shared prior ensemble, uncertainty calibration, and weighted imagination losses.
6. **Formal experiments and artifact**: baselines, scheduler, statistics, figures, release checks, and manuscript evidence.

Do not begin Plan 2 until Task 7 of this plan produces a passing Gate 1 report.

---

### Task 1: Pin the Python project and developer toolchain

**Files:**
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `environments/server-cu12.yml`
- Create: `src/shift_dreamer/__init__.py`
- Create: `tests/test_package.py`

**Interfaces:**
- Consumes: no project code.
- Produces: `shift_dreamer.__version__: str`, Python 3.11 package metadata, and the server Conda environment specification consumed after Task 4.

- [ ] **Step 1: Write the failing package import test**

```python
# tests/test_package.py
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
```

- [ ] **Step 2: Run the dependency-free local test and verify the missing-package failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_package.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'shift_dreamer'`.

- [ ] **Step 3: Create the pinned project metadata and package**

```text
# .python-version
3.11
```

```toml
# pyproject.toml
[build-system]
requires = ["setuptools==80.9.0"]
build-backend = "setuptools.build_meta"

[project]
name = "shift-dreamer"
version = "0.1.0"
description = "Continual DreamerV3 under open-world environment shifts"
requires-python = ">=3.11,<3.12"
dependencies = []

[project.optional-dependencies]
dev = [
  "pytest==8.4.1",
  "ruff==0.12.5",
  "pyright==1.1.403",
]

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"

[tool.ruff]
target-version = "py311"
line-length = 88
src = ["src", "tests", "tools"]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]

[tool.pyright]
pythonVersion = "3.11"
typeCheckingMode = "standard"
include = ["src", "tools"]
exclude = ["third_party", "outputs"]
```

```yaml
# environments/server-cu12.yml
name: shift-dreamer
channels:
  - conda-forge
  - nvidia
dependencies:
  - python=3.11
  - pip=25.1
  - pip:
      - -r requirements/dreamerv3-cu12.txt
      - -e .[dev]
```

```python
# src/shift_dreamer/__init__.py
"""SHIFT-Dreamer research package."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Run dependency-free local checks without creating an environment**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_package.py -v
python -m compileall -q src tests
```

Expected: two pytest tests pass and compileall exits 0. Ruff and Pyright run in the server Conda environment after Task 4 creates the referenced requirements file.

- [ ] **Step 5: Commit the package foundation**

```powershell
git add .python-version pyproject.toml environments/server-cu12.yml src/shift_dreamer/__init__.py tests/test_package.py
git commit -m "build: pin SHIFT-Dreamer Python toolchain"
```

---

### Task 2: Implement deterministic upstream provenance

**Files:**
- Create: `src/shift_dreamer/provenance.py`
- Create: `tests/test_provenance.py`

**Interfaces:**
- Consumes: `pathlib.Path` source roots.
- Produces: `build_manifest(root: Path, source: str, version: str) -> dict[str, object]`, `write_manifest(root: Path, manifest: Mapping[str, object]) -> Path`, and `verify_manifest(root: Path) -> list[str]`.

- [ ] **Step 1: Write failing manifest and tamper-detection tests**

```python
# tests/test_provenance.py
import json
from pathlib import Path

from shift_dreamer.provenance import (
    build_manifest,
    verify_manifest,
    write_manifest,
)


def test_manifest_is_sorted_and_excludes_generated_files(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_text("b = 2\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"ignored")

    manifest = build_manifest(tmp_path, source="fixture", version="3.3.1")

    assert [item["path"] for item in manifest["files"]] == ["a.py", "b.py"]
    assert manifest["file_count"] == 2


def test_verify_manifest_reports_modified_file(tmp_path: Path) -> None:
    target = tmp_path / "dreamerv3" / "agent.py"
    target.parent.mkdir()
    target.write_text("original\n", encoding="utf-8")
    write_manifest(
        tmp_path,
        build_manifest(tmp_path, source="fixture", version="3.3.1"),
    )
    target.write_text("changed\n", encoding="utf-8")

    errors = verify_manifest(tmp_path)

    assert errors == ["modified: dreamerv3/agent.py"]


def test_written_manifest_is_valid_json(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    path = write_manifest(
        tmp_path,
        build_manifest(tmp_path, source="fixture", version="3.3.1"),
    )
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == "3.3.1"
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_provenance.py -v
```

Expected: FAIL during collection because `shift_dreamer.provenance` does not exist.

- [ ] **Step 3: Implement manifest construction and verification**

```python
# src/shift_dreamer/provenance.py
"""Hash-based provenance for the immutable DreamerV3 snapshot."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANIFEST_NAME = "UPSTREAM.json"
IGNORED_PARTS = frozenset({".git", "__pycache__", ".pytest_cache"})


def source_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if relative.name == MANIFEST_NAME:
            continue
        if any(part in IGNORED_PARTS for part in relative.parts):
            continue
        if path.suffix == ".pyc":
            continue
        yield path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path, source: str, version: str) -> dict[str, Any]:
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in source_files(root)
    ]
    return {
        "schema_version": 1,
        "source": source,
        "version": version,
        "git_commit": None,
        "acquired_at": datetime.now(UTC).isoformat(),
        "file_count": len(files),
        "files": files,
    }


def write_manifest(root: Path, manifest: Mapping[str, object]) -> Path:
    path = root / MANIFEST_NAME
    payload = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True)
    path.write_text(payload + "\n", encoding="utf-8")
    return path


def verify_manifest(root: Path) -> list[str]:
    path = root / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {item["path"]: item for item in manifest["files"]}
    actual = {
        item.relative_to(root).as_posix(): item for item in source_files(root)
    }
    errors: list[str] = []
    for relative in sorted(expected.keys() - actual.keys()):
        errors.append(f"missing: {relative}")
    for relative in sorted(actual.keys() - expected.keys()):
        errors.append(f"unexpected: {relative}")
    for relative in sorted(expected.keys() & actual.keys()):
        if sha256_file(actual[relative]) != expected[relative]["sha256"]:
            errors.append(f"modified: {relative}")
    return errors
```

- [ ] **Step 4: Run targeted and static checks**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_provenance.py -v
python -m compileall -q src/shift_dreamer/provenance.py tests/test_provenance.py
```

Expected: three tests pass and compileall exits 0. Ruff and Pyright run after the server Conda environment is created.

- [ ] **Step 5: Commit provenance support**

```powershell
git add src/shift_dreamer/provenance.py tests/test_provenance.py
git commit -m "feat: add immutable upstream provenance"
```

---

### Task 3: Ingest the provided DreamerV3 snapshot without modifying it

**Files:**
- Create: `tools/ingest_upstream.py`
- Create: `tests/tools/test_ingest_upstream.py`
- Create during execution: `third_party/dreamerv3_upstream/**`

**Interfaces:**
- Consumes: `build_manifest`, `source_files`, and `write_manifest` from Task 2.
- Produces: `ingest(source: Path, destination: Path, version: str) -> Path` returning the written manifest path.

- [ ] **Step 1: Write failing ingestion safety tests**

```python
# tests/tools/test_ingest_upstream.py
from pathlib import Path

import pytest

from tools.ingest_upstream import ingest


def make_source(root: Path) -> Path:
    source = root / "source"
    (source / "dreamerv3").mkdir(parents=True)
    (source / "dreamerv3" / "agent.py").write_text("agent\n", encoding="utf-8")
    (source / "embodied").mkdir()
    (source / "embodied" / "core.py").write_text("core\n", encoding="utf-8")
    (source / "LICENSE").write_text("MIT\n", encoding="utf-8")
    return source


def test_ingest_copies_source_and_writes_manifest(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    destination = tmp_path / "third_party" / "dreamerv3_upstream"

    manifest = ingest(source, destination, version="3.3.1")

    assert (destination / "dreamerv3" / "agent.py").read_text() == "agent\n"
    assert manifest == destination / "UPSTREAM.json"
    assert not (source / "UPSTREAM.json").exists()


def test_ingest_refuses_nonempty_destination(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "keep.txt").write_text("keep\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="destination is not empty"):
        ingest(source, destination, version="3.3.1")


def test_ingest_requires_license_and_packages(tmp_path: Path) -> None:
    source = tmp_path / "invalid"
    source.mkdir()
    with pytest.raises(ValueError, match="missing required upstream path"):
        ingest(source, tmp_path / "destination", version="3.3.1")
```

- [ ] **Step 2: Run tests and verify the missing-tool failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/tools/test_ingest_upstream.py -v
```

Expected: FAIL during collection because `tools.ingest_upstream` does not exist.

- [ ] **Step 3: Implement guarded ingestion and its CLI**

```python
# tools/ingest_upstream.py
"""Copy and seal the user-provided DreamerV3 snapshot."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from shift_dreamer.provenance import build_manifest, source_files, write_manifest

REQUIRED_PATHS = (
    Path("dreamerv3") / "agent.py",
    Path("dreamerv3") / "rssm.py",
    Path("embodied") / "core" / "replay.py",
    Path("LICENSE"),
)


def ingest(source: Path, destination: Path, version: str) -> Path:
    source = source.resolve(strict=True)
    destination = destination.resolve(strict=False)
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside the source tree")
    for relative in REQUIRED_PATHS:
        if not (source / relative).exists():
            raise ValueError(f"missing required upstream path: {relative.as_posix()}")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for path in source_files(source):
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = build_manifest(destination, source=str(source), version=version)
    return write_manifest(destination, manifest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--version", default="3.3.1")
    args = parser.parse_args()
    manifest = ingest(args.source, args.destination, args.version)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run ingestion tests and static checks**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/tools/test_ingest_upstream.py -v
python -m compileall -q tools/ingest_upstream.py tests/tools/test_ingest_upstream.py
```

Expected: three tests pass and compileall exits 0. Ruff and Pyright run after the server Conda environment is created.

- [ ] **Step 5: Record the original snapshot hash, ingest it, and prove it was unchanged**

Run:

```powershell
$source = 'C:\Users\yunxiang\Desktop\dreamerv3-main'
$before = Get-FileHash -Algorithm SHA256 "$source\dreamerv3\agent.py"
$env:PYTHONPATH='src'
python tools/ingest_upstream.py `
  --source $source `
  --destination third_party/dreamerv3_upstream `
  --version 3.3.1
$after = Get-FileHash -Algorithm SHA256 "$source\dreamerv3\agent.py"
if ($before.Hash -ne $after.Hash) { throw 'Original DreamerV3 source changed' }
python -c "from pathlib import Path; from shift_dreamer.provenance import verify_manifest; errors=verify_manifest(Path('third_party/dreamerv3_upstream')); assert not errors, errors"
```

Expected: the before/after hashes match and manifest verification exits 0.

- [ ] **Step 6: Commit the ingestion tool and sealed snapshot**

```powershell
git add tools/ingest_upstream.py tests/tools/test_ingest_upstream.py third_party/dreamerv3_upstream
git commit -m "build: ingest verified DreamerV3 snapshot"
```

---

### Task 4: Generate the Linux server CUDA dependency profile

**Files:**
- Create: `src/shift_dreamer/environment.py`
- Create: `tools/render_requirements.py`
- Create: `tests/test_environment.py`
- Create during execution: `requirements/dreamerv3-cu12.txt`

**Interfaces:**
- Consumes: the copied `third_party/dreamerv3_upstream/requirements.txt`.
- Produces: `render_server_requirements(lines: list[str]) -> list[str]` and the requirements file referenced by `environments/server-cu12.yml`.

- [ ] **Step 1: Write failing CUDA profile validation tests**

```python
# tests/test_environment.py
import pytest

from shift_dreamer.environment import render_server_requirements


UPSTREAM = [
    "chex",
    "jax[cuda12]==0.4.33",
    "numpy<2  # compatibility",
    "nvidia-cuda-nvcc-cu12<=12.2",
]


def test_server_profile_preserves_cuda_upstream_requirements() -> None:
    assert render_server_requirements(["", *UPSTREAM, ""]) == UPSTREAM


def test_server_profile_requires_pinned_cuda_jax() -> None:
    with pytest.raises(ValueError, match="jax CUDA 12 pin"):
        render_server_requirements(["chex", "jax==0.4.33"])
```

- [ ] **Step 2: Run tests and verify the missing-module failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_environment.py -v
```

Expected: FAIL because `shift_dreamer.environment` does not exist.

- [ ] **Step 3: Implement deterministic server requirement validation**

```python
# src/shift_dreamer/environment.py
"""Linux server environment profile generation."""

from __future__ import annotations


def render_server_requirements(lines: list[str]) -> list[str]:
    cleaned = [line for line in lines if line.strip()]
    if "jax[cuda12]==0.4.33" not in cleaned:
        raise ValueError("upstream requirements must contain the JAX CUDA 12 pin")
    return cleaned
```

```python
# tools/render_requirements.py
from __future__ import annotations

import argparse
from pathlib import Path

from shift_dreamer.environment import render_server_requirements


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = args.upstream.read_text(encoding="utf-8").splitlines()
    rendered = render_server_requirements(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rendered) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run local logic tests and generate the server profile**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_environment.py -v
python tools/render_requirements.py --upstream third_party/dreamerv3_upstream/requirements.txt --output requirements/dreamerv3-cu12.txt
Select-String -Path requirements/dreamerv3-cu12.txt -Pattern 'jax\[cuda12\]==0.4.33'
```

Expected: two tests pass and Select-String finds exactly one pinned CUDA JAX line.

- [ ] **Step 5: Create the Conda environment on the Linux server and run static checks**

Run on the server from the project root:

```bash
conda env create -f environments/server-cu12.yml
conda run -n shift-dreamer pytest tests/test_package.py tests/test_provenance.py tests/tools/test_ingest_upstream.py tests/test_environment.py -q
conda run -n shift-dreamer ruff check src tests tools
conda run -n shift-dreamer pyright
conda run -n shift-dreamer python -m compileall -q src tests tools
```

Expected: the Conda environment is created, all existing tests pass, and every static check exits 0.

- [ ] **Step 6: Commit the server environment profile**

```powershell
git add src/shift_dreamer/environment.py tools/render_requirements.py tests/test_environment.py requirements environments/server-cu12.yml
git commit -m "build: add DreamerV3 server CUDA profile"
```

---

### Task 5: Add a strict runtime preflight

**Files:**
- Create: `src/shift_dreamer/preflight.py`
- Create: `tools/preflight.py`
- Create: `tests/test_preflight.py`

**Interfaces:**
- Consumes: `RuntimeFacts` collected inside the Linux server Conda environment and upstream manifest verification.
- Produces: `check_server_runtime(facts: RuntimeFacts) -> list[str]` and a CLI that exits 0 only when the Python/JAX/CUDA/RTX 4090 runtime and snapshot are valid.

- [ ] **Step 1: Write failing runtime validation tests**

```python
# tests/test_preflight.py
from shift_dreamer.preflight import RuntimeFacts, check_server_runtime


def test_valid_two_gpu_server_runtime_has_no_errors() -> None:
    facts = RuntimeFacts(
        python=(3, 11),
        jax_version="0.4.33",
        platform="gpu",
        device_count=2,
        gpu_names=("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090"),
    )
    assert check_server_runtime(facts) == []


def test_python_313_and_wrong_jax_are_rejected() -> None:
    facts = RuntimeFacts(
        python=(3, 13),
        jax_version="0.5.0",
        platform="cpu",
        device_count=1,
        gpu_names=("CPU",),
    )
    assert check_server_runtime(facts) == [
        "expected Python 3.11, found 3.13",
        "expected JAX 0.4.33, found 0.5.0",
        "expected CUDA backend, found cpu",
        "expected 2 or 3 visible GPUs, found 1",
        "expected RTX 4090, found CPU",
    ]


def test_server_rejects_non_4090_device() -> None:
    facts = RuntimeFacts(
        python=(3, 11),
        jax_version="0.4.33",
        platform="gpu",
        device_count=2,
        gpu_names=("NVIDIA A100", "NVIDIA GeForce RTX 4090"),
    )
    assert check_server_runtime(facts) == ["expected RTX 4090, found NVIDIA A100"]
```

- [ ] **Step 2: Run tests and verify the missing-module failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_preflight.py -v
```

Expected: FAIL because `shift_dreamer.preflight` does not exist.

- [ ] **Step 3: Implement fact collection and validation**

```python
# src/shift_dreamer/preflight.py
"""Runtime and hardware validation."""

from __future__ import annotations

import sys
from dataclasses import dataclass

@dataclass(frozen=True)
class RuntimeFacts:
    python: tuple[int, int]
    jax_version: str
    platform: str
    device_count: int
    gpu_names: tuple[str, ...]


def collect_runtime_facts() -> RuntimeFacts:
    import jax

    devices = jax.devices()
    return RuntimeFacts(
        python=sys.version_info[:2],
        jax_version=jax.__version__,
        platform=jax.default_backend(),
        device_count=len(devices),
        gpu_names=tuple(device.device_kind for device in devices),
    )


def check_server_runtime(facts: RuntimeFacts) -> list[str]:
    errors: list[str] = []
    if facts.python != (3, 11):
        errors.append(
            f"expected Python 3.11, found {facts.python[0]}.{facts.python[1]}"
        )
    if facts.jax_version != "0.4.33":
        errors.append(f"expected JAX 0.4.33, found {facts.jax_version}")
    if facts.platform not in {"gpu", "cuda"}:
        errors.append(f"expected CUDA backend, found {facts.platform}")
    if facts.device_count not in {2, 3}:
        errors.append(f"expected 2 or 3 visible GPUs, found {facts.device_count}")
    for name in facts.gpu_names:
        if "RTX 4090" not in name:
            errors.append(f"expected RTX 4090, found {name}")
    return errors
```

```python
# tools/preflight.py
from __future__ import annotations

import argparse
from pathlib import Path

from shift_dreamer.preflight import check_server_runtime, collect_runtime_facts
from shift_dreamer.provenance import verify_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("third_party/dreamerv3_upstream"),
    )
    args = parser.parse_args()
    errors = verify_manifest(args.upstream)
    errors.extend(check_server_runtime(collect_runtime_facts()))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run dependency-free local unit tests and compilation**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_preflight.py -v
python -m compileall -q src/shift_dreamer/preflight.py tools/preflight.py tests/test_preflight.py
```

Expected: three tests pass and compileall exits 0 without importing JAX locally.

- [ ] **Step 5: Run the preflight and static checks in the server Conda environment**

Run:

```bash
conda run -n shift-dreamer python tools/preflight.py
conda run -n shift-dreamer ruff check src tests tools
conda run -n shift-dreamer pyright
```

Expected: output ends with `Preflight passed`; Ruff and Pyright exit 0. Do not weaken Python, JAX, CUDA, GPU-count, GPU-model, or provenance checks.

- [ ] **Step 6: Commit runtime preflight**

```powershell
git add src/shift_dreamer/preflight.py tools/preflight.py tests/test_preflight.py
git commit -m "build: validate DreamerV3 server runtime"
```

---

### Task 6: Define immutable experiment identities and run directories

**Files:**
- Create: `src/shift_dreamer/experiments/__init__.py`
- Create: `src/shift_dreamer/experiments/identity.py`
- Create: `tests/experiments/test_identity.py`

**Interfaces:**
- Consumes: a JSON-compatible configuration mapping, method name, task name, and seed.
- Produces: `config_digest(config: Mapping[str, object]) -> str`, `RunIdentity`, and `reserve_run(root: Path, identity: RunIdentity, config: Mapping[str, object]) -> Path`.

- [ ] **Step 1: Write failing deterministic identity tests**

```python
# tests/experiments/test_identity.py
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
    identity = RunIdentity("dreamerv3", "dmc_cartpole_swingup", 0, config_digest(config))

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
```

- [ ] **Step 2: Run tests and verify the missing-module failure**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/experiments/test_identity.py -v
```

Expected: FAIL because `shift_dreamer.experiments.identity` does not exist.

- [ ] **Step 3: Implement canonical hashing and atomic reservation**

```python
# src/shift_dreamer/experiments/__init__.py
"""Experiment identity and artifact helpers."""
```

```python
# src/shift_dreamer/experiments/identity.py
"""Immutable experiment identities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path


def canonical_json(config: Mapping[str, object]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_digest(config: Mapping[str, object]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RunIdentity:
    method: str
    task: str
    seed: int
    digest: str

    @property
    def slug(self) -> str:
        return f"{self.method}__{self.task}__s{self.seed}__{self.digest}"


def reserve_run(
    root: Path,
    identity: RunIdentity,
    config: Mapping[str, object],
) -> Path:
    run_dir = root / identity.slug
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"run already exists: {run_dir}") from error
    (run_dir / "identity.json").write_text(
        json.dumps(asdict(identity), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_dir
```

- [ ] **Step 4: Run tests and static checks**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/experiments/test_identity.py -v
python -m compileall -q src/shift_dreamer/experiments tests/experiments
```

Expected: three tests pass and compileall exits 0. Ruff and Pyright run in the server Conda environment during Task 7 verification.

- [ ] **Step 5: Commit experiment identity support**

```powershell
git add src/shift_dreamer/experiments tests/experiments
git commit -m "feat: add immutable experiment identities"
```

---

### Task 7: Run the unchanged DreamerV3 baseline and generate Gate 1 evidence

**Files:**
- Create: `src/shift_dreamer/upstream.py`
- Create: `tools/run_baseline.py`
- Create: `tools/write_gate_report.py`
- Create: `tests/test_upstream.py`
- Create: `tests/tools/test_write_gate_report.py`
- Create during execution: `docs/gates/gate-01-baseline.md`

**Interfaces:**
- Consumes: verified upstream root, the Linux server CUDA Conda environment, DreamerV3 CLI arguments, and `RunIdentity`.
- Produces: `build_upstream_command(...) -> list[str]`, an isolated baseline subprocess, and a Gate 1 Markdown report generated from run artifacts.

- [ ] **Step 1: Write failing command and report tests**

```python
# tests/test_upstream.py
import sys
from pathlib import Path
from types import SimpleNamespace

from shift_dreamer.upstream import build_upstream_command
from tools.run_baseline import run_baseline


def test_command_runs_copied_upstream_main(tmp_path: Path) -> None:
    root = tmp_path / "dreamerv3_upstream"
    main = root / "dreamerv3" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text("print('ok')\n", encoding="utf-8")

    command = build_upstream_command(root, ["--configs", "debug"])

    assert command == [sys.executable, str(main), "--configs", "debug"]


def test_run_baseline_reserves_identity_before_subprocess(
    tmp_path: Path, monkeypatch
) -> None:
    upstream = tmp_path / "upstream"
    main = upstream / "dreamerv3" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text("print('ok')\n", encoding="utf-8")
    captured: list[list[str]] = []
    monkeypatch.setattr(
        "tools.run_baseline.require_verified_upstream", lambda _root: None
    )
    monkeypatch.setattr(
        "tools.run_baseline.subprocess.run",
        lambda command, check: captured.append(command)
        or SimpleNamespace(returncode=0),
    )

    returncode, run_dir = run_baseline(
        upstream,
        tmp_path / "outputs",
        "dmc_cartpole_swingup",
        0,
        200,
    )

    assert returncode == 0
    assert (run_dir / "identity.json").is_file()
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "exit_code.txt").read_text(encoding="utf-8") == "0\n"
    assert str(run_dir) in captured[0]
```

```python
# tests/tools/test_write_gate_report.py
import json
from pathlib import Path

from tools.write_gate_report import write_gate_report


def test_gate_report_contains_measured_run_evidence(tmp_path: Path) -> None:
    run_dirs = []
    for seed in range(3):
        run_dir = tmp_path / f"run-{seed}"
        run_dir.mkdir()
        (run_dir / "identity.json").write_text(
            json.dumps(
                {
                    "method": "dreamerv3",
                    "task": "dmc_cartpole_swingup",
                    "seed": seed,
                    "digest": f"abc{seed}",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "metrics.jsonl").write_text(
            json.dumps(
                {"step": 2000, "episode/score": 12.5, "fps/policy": 4.0}
            )
            + "\n",
            encoding="utf-8",
        )
        run_dirs.append(run_dir)

    output = tmp_path / "gate.md"
    write_gate_report(run_dirs, output)

    text = output.read_text(encoding="utf-8")
    assert "dmc_cartpole_swingup" in text
    assert "12.5" in text
    assert "PASS" in text
```

- [ ] **Step 2: Run tests and verify the missing-module failures**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_upstream.py tests/tools/test_write_gate_report.py -v
```

Expected: FAIL because `shift_dreamer.upstream` and `tools.write_gate_report` do not exist.

- [ ] **Step 3: Implement isolated upstream command construction**

```python
# src/shift_dreamer/upstream.py
"""Isolated execution of the immutable DreamerV3 baseline."""

from __future__ import annotations

import sys
from pathlib import Path

from shift_dreamer.provenance import verify_manifest


def build_upstream_command(root: Path, arguments: list[str]) -> list[str]:
    main = root / "dreamerv3" / "main.py"
    if not main.is_file():
        raise FileNotFoundError(f"missing upstream entry point: {main}")
    return [sys.executable, str(main), *arguments]


def require_verified_upstream(root: Path) -> None:
    errors = verify_manifest(root)
    if errors:
        detail = "\n".join(errors)
        raise RuntimeError(f"upstream verification failed:\n{detail}")
```

```python
# tools/run_baseline.py
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

from shift_dreamer.experiments.identity import RunIdentity, config_digest, reserve_run
from shift_dreamer.upstream import build_upstream_command, require_verified_upstream


def baseline_config(task: str, seed: int, steps: int) -> dict[str, Any]:
    return {
        "method": "dreamerv3",
        "configs": ["dmc_proprio", "debug"],
        "task": task,
        "seed": seed,
        "steps": steps,
        "profile": "cu12",
        "logger_outputs": ["jsonl"],
    }


def run_baseline(
    upstream: Path,
    output_root: Path,
    task: str,
    seed: int,
    steps: int,
) -> tuple[int, Path]:
    require_verified_upstream(upstream)
    config = baseline_config(task, seed, steps)
    identity = RunIdentity("dreamerv3", task, seed, config_digest(config))
    run_dir = reserve_run(output_root, identity, config)
    arguments = [
        "--configs",
        "dmc_proprio",
        "debug",
        "--task",
        task,
        "--seed",
        str(seed),
        "--run.steps",
        str(steps),
        "--logdir",
        str(run_dir),
        "--jax.platform",
        "cuda",
        "--logger.outputs",
        "[jsonl]",
    ]
    result = subprocess.run(build_upstream_command(upstream, arguments), check=False)
    (run_dir / "exit_code.txt").write_text(
        f"{result.returncode}\n", encoding="utf-8"
    )
    return result.returncode, run_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=Path("third_party/dreamerv3_upstream"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    returncode, run_dir = run_baseline(
        args.upstream,
        args.output_root,
        args.task,
        args.seed,
        args.steps,
    )
    print(run_dir)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Implement evidence-only Gate 1 report generation**

```python
# tools/write_gate_report.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def latest_metrics(path: Path) -> dict[str, Any]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines:
        raise ValueError(f"metrics file is empty: {path}")
    merged: dict[str, Any] = {}
    for line in lines:
        merged.update(json.loads(line))
    return merged


def write_gate_report(run_dirs: list[Path], output: Path) -> None:
    rows: list[str] = []
    for run_dir in sorted(run_dirs):
        identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
        metrics = latest_metrics(run_dir / "metrics.jsonl")
        score = metrics.get("episode/score")
        fps = metrics.get("fps/policy")
        if score is None or fps is None:
            raise ValueError(f"required baseline metrics missing: {run_dir}")
        rows.append(
            f"| {identity['task']} | {identity['seed']} | {identity['digest']} | {score} | {fps} | PASS |"
        )
    if len(rows) != 3:
        raise ValueError(f"exactly three baseline runs are required, found {len(rows)}")
    text = "\n".join(
        [
            "# Gate 1: DreamerV3 Baseline",
            "",
            "| Task | Seed | Config | Final score | Policy FPS | Status |",
            "| --- | ---: | --- | ---: | ---: | --- |",
            *rows,
            "",
            "Gate result: PASS",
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
    write_gate_report(args.runs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run tests and static checks**

Run:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests/test_upstream.py tests/tools/test_write_gate_report.py -v
python -m compileall -q src/shift_dreamer/upstream.py tools/run_baseline.py tools/write_gate_report.py tests/test_upstream.py tests/tools/test_write_gate_report.py
```

Expected: three tests pass and compileall exits 0.

- [ ] **Step 6: Run unchanged upstream tests before the baseline smoke run**

Run:

```bash
conda run -n shift-dreamer pytest third_party/dreamerv3_upstream/embodied/tests/test_replay.py third_party/dreamerv3_upstream/embodied/tests/test_driver.py -q
```

Expected: all selected upstream tests pass in the Linux server Conda environment.

- [ ] **Step 7: Execute three deterministic debug baselines**

Run each seed through the identity-aware launcher. It creates a hash-named directory before invoking upstream and rejects duplicates.

```bash
conda run -n shift-dreamer python tools/preflight.py
conda run -n shift-dreamer python tools/run_baseline.py --task dmc_cartpole_swingup --seed 0 --steps 2000
conda run -n shift-dreamer python tools/run_baseline.py --task dmc_cartpole_swingup --seed 1 --steps 2000
conda run -n shift-dreamer python tools/run_baseline.py --task dmc_cartpole_swingup --seed 2 --steps 2000
```

Expected: every server run exits 0 and produces `metrics.jsonl`, `scores.jsonl`, `config.yaml`, and a checkpoint.

- [ ] **Step 8: Generate and inspect the Gate 1 report**

Run:

```bash
runs=(outputs/baselines/*)
conda run -n shift-dreamer python tools/write_gate_report.py --runs "${runs[@]}" --output docs/gates/gate-01-baseline.md
cat docs/gates/gate-01-baseline.md
```

Expected: the report contains three PASS rows with measured score and FPS values. Do not hand-edit measured fields.

- [ ] **Step 9: Run the complete foundation verification**

Run:

```bash
conda run -n shift-dreamer pytest -q
conda run -n shift-dreamer ruff check src tests tools
conda run -n shift-dreamer pyright
conda run -n shift-dreamer python -m compileall -q src tests tools
conda run -n shift-dreamer python -c "from pathlib import Path; from shift_dreamer.provenance import verify_manifest; errors=verify_manifest(Path('third_party/dreamerv3_upstream')); assert not errors, errors"
git diff --check
```

Expected: all tests pass, static checks exit 0, the upstream manifest is clean, and Git reports no whitespace errors.

- [ ] **Step 10: Commit Gate 1 tooling and evidence**

```powershell
git add src/shift_dreamer/upstream.py tools/run_baseline.py tools/write_gate_report.py tests/test_upstream.py tests/tools/test_write_gate_report.py docs/gates/gate-01-baseline.md
git commit -m "test: establish verified DreamerV3 baseline gate"
```

---

## Foundation Completion Checklist

Before authoring or executing the Shift Benchmark plan, verify all statements below with fresh command output:

- [ ] `git status --short` is empty.
- [ ] `conda run -n shift-dreamer python --version` is Python 3.11.x on the Linux server.
- [ ] `tools/preflight.py` passes in the server Conda environment used for the baseline.
- [ ] `verify_manifest()` returns an empty error list.
- [ ] The original desktop `dreamerv3-main` file hash matches the pre-ingestion hash.
- [ ] The copied upstream targeted tests pass.
- [ ] Three baseline smoke runs produce complete artifacts.
- [ ] `docs/gates/gate-01-baseline.md` is generated from those artifacts and committed.
- [ ] Full project pytest, Ruff, Pyright, compileall, and `git diff --check` pass.

Only after this checklist passes should the next plan define deterministic shift schedules and environment wrappers.
