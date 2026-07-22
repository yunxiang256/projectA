from pathlib import Path

import pytest

from tools.ingest_upstream import ingest


def make_source(root: Path) -> Path:
    source = root / "source"
    (source / "dreamerv3").mkdir(parents=True)
    (source / "dreamerv3" / "agent.py").write_text("agent\n", encoding="utf-8")
    (source / "dreamerv3" / "rssm.py").write_text("rssm\n", encoding="utf-8")
    (source / "embodied" / "core").mkdir(parents=True)
    (source / "embodied" / "core" / "replay.py").write_text(
        "replay\n",
        encoding="utf-8",
    )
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


@pytest.mark.parametrize(
    ("missing_relative", "expected_message"),
    [
        (
            Path("dreamerv3") / "agent.py",
            "missing required upstream path: dreamerv3/agent.py",
        ),
        (
            Path("dreamerv3") / "rssm.py",
            "missing required upstream path: dreamerv3/rssm.py",
        ),
        (
            Path("embodied") / "core" / "replay.py",
            "missing required upstream path: embodied/core/replay.py",
        ),
        (Path("LICENSE"), "missing required upstream path: LICENSE"),
    ],
)
def test_ingest_reports_each_missing_required_path(
    tmp_path: Path,
    missing_relative: Path,
    expected_message: str,
) -> None:
    source = make_source(tmp_path)
    (source / missing_relative).unlink()

    with pytest.raises(ValueError, match=expected_message):
        ingest(source, tmp_path / "destination", version="3.3.1")
