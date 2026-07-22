"""Hash-based provenance for the immutable DreamerV3 snapshot."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

MANIFEST_NAME = "UPSTREAM.json"
IGNORED_PARTS = frozenset({".git", "__pycache__", ".pytest_cache"})


class _ManifestFile(TypedDict):
    path: str
    size: int
    sha256: str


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


def _manifest_files(manifest: Any) -> list[_ManifestFile] | None:
    if not isinstance(manifest, dict):
        return None

    files = manifest.get("files")
    if not isinstance(files, list):
        return None

    validated: list[_ManifestFile] = []
    seen_paths: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            return None

        relative = item.get("path")
        size = item.get("size")
        sha256 = item.get("sha256")
        if (
            not isinstance(relative, str)
            or type(size) is not int
            or not isinstance(sha256, str)
        ):
            return None
        if relative in seen_paths:
            return None

        seen_paths.add(relative)
        validated.append({"path": relative, "size": size, "sha256": sha256})
    return validated


def verify_manifest(root: Path) -> list[str]:
    path = root / MANIFEST_NAME
    if not path.is_file():
        return [f"manifest missing: {MANIFEST_NAME}"]

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ["manifest malformed: invalid JSON"]

    manifest_files = _manifest_files(manifest)
    if manifest_files is None:
        return ["manifest malformed: invalid schema"]

    expected = {item["path"]: item for item in manifest_files}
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
