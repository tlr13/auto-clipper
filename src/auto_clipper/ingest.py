"""Video ingestion module for YouTube URLs and local video files."""

from __future__ import annotations

import shutil
from pathlib import Path

from auto_clipper.models import VideoSource


def ingest_youtube(url: str, output_dir: Path) -> VideoSource:
    """Download a YouTube video into `output_dir` using `yt-dlp`.

    Planned for Phase 1 implementation.
    """
    raise NotImplementedError("YouTube ingestion with yt-dlp is planned for Phase 1.")


def ingest_local_file(source_path: Path, output_dir: Path) -> VideoSource:
    """Copy a local video file into the workspace `output_dir`."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / source_path.name
    if source_path.resolve() != destination.resolve():
        shutil.copy2(source_path, destination)

    return VideoSource(
        source_type="local",
        original_input=str(source_path),
        local_path=destination,
        title=destination.stem,
    )
