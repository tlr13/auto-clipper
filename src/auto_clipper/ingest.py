"""Video ingestion module for YouTube URLs (with heatmap & chapters) and local files."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.config import resolve_binary
from auto_clipper.models import Chapter, HeatmapPoint, VideoSource

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def probe_video_duration(video_path: Path, *, ffprobe_bin: str | None = None) -> float | None:
    """Return video duration in seconds via `ffprobe`, or None if unavailable."""
    probe_exe = ffprobe_bin or resolve_binary("ffprobe")
    if not probe_exe or not video_path.is_file():
        return None

    try:
        result = subprocess.run(
            [
                probe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return round(float(result.stdout.strip()), 3)
    except (OSError, ValueError):
        return None
    return None


def parse_chapters(raw_chapters: list[dict[str, Any]] | None) -> list[Chapter]:
    """Parse yt-dlp `chapters` list into validated `Chapter` objects."""
    if not raw_chapters:
        return []
    parsed: list[Chapter] = []
    for item in raw_chapters:
        try:
            start = max(0.0, float(item.get("start_time", 0.0)))
            end = max(start, float(item.get("end_time", start)))
            title = str(item.get("title", "")).strip()
            if title:
                parsed.append(Chapter(start_time=start, end_time=end, title=title))
        except (TypeError, ValueError):
            continue
    return parsed


def parse_heatmap(raw_heatmap: list[dict[str, Any]] | None) -> list[HeatmapPoint]:
    """Parse yt-dlp `heatmap` (YouTube Most Replayed) list into `HeatmapPoint` objects."""
    if not raw_heatmap:
        return []
    parsed: list[HeatmapPoint] = []
    for item in raw_heatmap:
        try:
            start = max(0.0, float(item.get("start_time", 0.0)))
            end = max(start, float(item.get("end_time", start)))
            val = min(1.0, max(0.0, float(item.get("value", 0.0))))
            parsed.append(HeatmapPoint(start_time=start, end_time=end, value=val))
        except (TypeError, ValueError):
            continue
    return parsed


def _find_cached_video(output_dir: Path, video_id: str) -> Path | None:
    """Return an existing downloaded video file matching `video_id` if present."""
    for ext in ("mp4", "mkv", "webm", "mov"):
        candidate = output_dir / f"{video_id}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def ingest_youtube(
    url: str,
    output_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoSource:
    """Download a YouTube video into `output_dir` and extract chapters & heatmap."""
    cleaned_url = url.strip()
    if not cleaned_url:
        raise ValueError("YouTube URL cannot be empty.")

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install -e .[dev]` in your virtual environment."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_ffmpeg = resolve_binary(ffmpeg_bin or "ffmpeg")

    base_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if resolved_ffmpeg:
        base_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)

    _notify(progress_callback, "Mengambil metadata YouTube (judul, chapters, heatmap)...")
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(cleaned_url, download=False)

    if not isinstance(info, dict):
        raise RuntimeError(f"Failed to extract YouTube metadata for URL: {cleaned_url}")

    video_id = str(info.get("id") or "youtube_video")
    title = str(info.get("title") or video_id).strip()
    duration = float(info["duration"]) if info.get("duration") is not None else None
    chapters = parse_chapters(info.get("chapters"))
    heatmap = parse_heatmap(info.get("heatmap"))

    cached_path = _find_cached_video(output_dir, video_id)
    if cached_path is not None:
        _notify(progress_callback, f"Video sudah ada di cache lokal: {cached_path.name}")
        local_path = cached_path
    else:
        _notify(progress_callback, f"Mengunduh video YouTube: {title}...")
        download_opts: dict[str, Any] = {
            **base_opts,
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        }
        with yt_dlp.YoutubeDL(download_opts) as ydl:
            dl_info = ydl.extract_info(cleaned_url, download=True)
            prepared = Path(ydl.prepare_filename(dl_info))

        local_path = _find_cached_video(output_dir, video_id) or prepared.with_suffix(".mp4")
        if not local_path.is_file():
            local_path = prepared
        if not local_path.is_file():
            raise FileNotFoundError(
                f"yt-dlp finished but output video was not found in {output_dir}"
            )

    if duration is None:
        duration = probe_video_duration(local_path)

    return VideoSource(
        source_type="youtube",
        original_input=cleaned_url,
        local_path=local_path,
        title=title,
        video_id=video_id,
        duration_seconds=duration,
        chapters=chapters,
        heatmap=heatmap,
    )


def ingest_local_file(
    source_path: Path,
    output_dir: Path,
    *,
    ffprobe_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoSource:
    """Copy a local video file into `output_dir` and probe its duration."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / source_path.name
    if source_path.resolve() != destination.resolve():
        _notify(progress_callback, f"Menyalin video lokal ke workspace: {source_path.name}")
        shutil.copy2(source_path, destination)

    duration = probe_video_duration(destination, ffprobe_bin=ffprobe_bin)
    return VideoSource(
        source_type="local",
        original_input=str(source_path),
        local_path=destination,
        title=destination.stem,
        video_id=destination.stem,
        duration_seconds=duration,
    )


def save_uploaded_bytes(
    filename: str,
    data: bytes,
    output_dir: Path,
    *,
    ffprobe_bin: str | None = None,
) -> VideoSource:
    """Persist uploaded video bytes (e.g. from Streamlit) into `output_dir`."""
    safe_name = Path(filename).name
    if not safe_name:
        raise ValueError("Uploaded filename cannot be empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / safe_name
    destination.write_bytes(data)

    duration = probe_video_duration(destination, ffprobe_bin=ffprobe_bin)
    return VideoSource(
        source_type="local",
        original_input=safe_name,
        local_path=destination,
        title=destination.stem,
        video_id=destination.stem,
        duration_seconds=duration,
    )
