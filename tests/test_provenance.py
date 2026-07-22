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
    (tmp_path / "standalone.pyc").write_bytes(b"ignored")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ignored\n", encoding="utf-8")
    (tmp_path / ".pytest_cache").mkdir()
    (tmp_path / ".pytest_cache" / "README.md").write_text(
        "ignored\n",
        encoding="utf-8",
    )
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"ignored")

    manifest = build_manifest(tmp_path, source="fixture", version="3.3.1")

    assert [item["path"] for item in manifest["files"]] == ["a.py", "b.py"]
    assert manifest["file_count"] == 2


def test_manifest_excludes_root_upstream_manifest(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    write_manifest(
        tmp_path,
        build_manifest(tmp_path, source="fixture", version="3.3.1"),
    )

    manifest = build_manifest(tmp_path, source="fixture", version="3.3.1")

    assert [item["path"] for item in manifest["files"]] == ["LICENSE"]
    assert verify_manifest(tmp_path) == []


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


def test_verify_manifest_reports_missing_unexpected_and_modified_in_order(
    tmp_path: Path,
) -> None:
    (tmp_path / "missing.txt").write_text("original\n", encoding="utf-8")
    (tmp_path / "modified.txt").write_text("original\n", encoding="utf-8")
    write_manifest(
        tmp_path,
        build_manifest(tmp_path, source="fixture", version="3.3.1"),
    )
    (tmp_path / "missing.txt").unlink()
    (tmp_path / "modified.txt").write_text("changed\n", encoding="utf-8")
    (tmp_path / "unexpected.txt").write_text("new\n", encoding="utf-8")

    errors = verify_manifest(tmp_path)

    assert errors == [
        "missing: missing.txt",
        "unexpected: unexpected.txt",
        "modified: modified.txt",
    ]


def test_verify_manifest_reports_missing_manifest(tmp_path: Path) -> None:
    assert verify_manifest(tmp_path) == ["manifest missing: UPSTREAM.json"]


def test_verify_manifest_reports_invalid_json(tmp_path: Path) -> None:
    (tmp_path / "UPSTREAM.json").write_text("{not json", encoding="utf-8")

    assert verify_manifest(tmp_path) == ["manifest malformed: invalid JSON"]


def test_verify_manifest_reports_invalid_schema(tmp_path: Path) -> None:
    invalid_manifests = [
        [],
        {"files": "not a list"},
        {"files": ["not an object"]},
        {"files": [{"path": 123, "size": 1, "sha256": "abc"}]},
        {"files": [{"path": "a.txt", "size": "1", "sha256": "abc"}]},
        {"files": [{"path": "a.txt", "size": 1, "sha256": 123}]},
        {
            "files": [
                {"path": "a.txt", "size": 1, "sha256": "abc"},
                {"path": "a.txt", "size": 1, "sha256": "def"},
            ],
        },
    ]

    for manifest in invalid_manifests:
        write_manifest(tmp_path, manifest)

        assert verify_manifest(tmp_path) == ["manifest malformed: invalid schema"]


def test_written_manifest_is_valid_json(tmp_path: Path) -> None:
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    path = write_manifest(
        tmp_path,
        build_manifest(tmp_path, source="fixture", version="3.3.1"),
    )
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == "3.3.1"
