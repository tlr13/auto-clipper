"""Video & audio-first ingestion for YouTube/Twitch/Kick URLs and local files."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.config import ensure_binary_dir_in_path, resolve_binary
from auto_clipper.models import Chapter, HeatmapPoint, VideoSource

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def probe_video_duration(video_path: Path, *, ffprobe_bin: str | None = None) -> float | None:
    """Return media duration in seconds via `ffprobe`, or None if unavailable."""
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
    """Return an existing downloaded full video file matching `video_id` if present."""
    for ext in ("mp4", "mkv", "webm", "mov"):
        candidate = output_dir / f"{video_id}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _find_cached_audio(output_dir: Path, video_id: str) -> Path | None:
    """Return an existing downloaded audio-only file matching `video_id` if present."""
    for ext in ("m4a", "webm", "opus", "mp3", "wav", "ogg"):
        candidate = output_dir / f"{video_id}_audio.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def ingest_youtube(
    url: str,
    output_dir: Path,
    *,
    audio_only: bool = False,
    ffmpeg_bin: str | None = None,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoSource:
    """Ingest a YouTube/Twitch/Kick URL, optionally downloading audio-only for fast discovery."""
    cleaned_url = url.strip()
    if not cleaned_url:
        raise ValueError("Video URL cannot be empty.")

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install -e .[dev]` in your virtual environment."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_ffmpeg = ensure_binary_dir_in_path(ffmpeg_bin or "ffmpeg")

    base_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if resolved_ffmpeg:
        base_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        base_opts["cookiefile"] = str(cookies_file)

    _notify(progress_callback, "Mengambil metadata video (judul, chapters, heatmap)...")
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(cleaned_url, download=False)

    if not isinstance(info, dict):
        raise RuntimeError(f"Failed to extract video metadata for URL: {cleaned_url}")

    video_id = str(info.get("id") or "youtube_video")
    title = str(info.get("title") or video_id).strip()
    duration = float(info["duration"]) if info.get("duration") is not None else None
    chapters = parse_chapters(info.get("chapters"))
    heatmap = parse_heatmap(info.get("heatmap"))

    cached_video = _find_cached_video(output_dir, video_id)
    is_audio_result = False

    if cached_video is not None:
        _notify(progress_callback, f"Video sudah ada di cache lokal: {cached_video.name}")
        local_path = cached_video
        is_audio_result = False
    elif audio_only:
        cached_audio = _find_cached_audio(output_dir, video_id)
        if cached_audio is not None:
            _notify(progress_callback, f"Audio sudah ada di cache lokal: {cached_audio.name}")
            local_path = cached_audio
            is_audio_result = True
        else:
            _notify(
                progress_callback,
                f"Mode Audio-First: mengunduh audio ringan saja untuk '{title}'...",
            )
            audio_opts: dict[str, Any] = {
                **base_opts,
                "format": "bestaudio[ext=m4a]/bestaudio/best",
                "outtmpl": str(output_dir / "%(id)s_audio.%(ext)s"),
            }
            with yt_dlp.YoutubeDL(audio_opts) as ydl:
                dl_info = ydl.extract_info(cleaned_url, download=True)
                prepared = Path(ydl.prepare_filename(dl_info))

            local_path = _find_cached_audio(output_dir, video_id) or prepared
            if not local_path.is_file():
                raise FileNotFoundError(
                    f"yt-dlp audio download finished but file was not found in {output_dir}"
                )
            is_audio_result = True
    else:
        _notify(progress_callback, f"Mengunduh video penuh: {title}...")
        download_opts: dict[str, Any] = {
            **base_opts,
            "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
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
        is_audio_result = False

    if duration is None:
        duration = probe_video_duration(local_path)

    return VideoSource(
        source_type="youtube",
        original_input=cleaned_url,
        local_path=local_path,
        title=title,
        video_id=video_id,
        duration_seconds=duration,
        is_audio_only=is_audio_result,
        chapters=chapters,
        heatmap=heatmap,
    )


def download_video_section(
    url: str,
    start_seconds: float,
    end_seconds: float,
    output_dir: Path,
    *,
    section_stem: str = "section",
    margin_seconds: float = 4.0,
    video_duration: float | None = None,
    ffmpeg_bin: str | None = None,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Path, float]:
    """Download ONLY a targeted `[start - margin, end + margin]` HD video slice via yt-dlp.

    Returns `(downloaded_path, actual_section_start_offset)` so FFmpeg can trim
    frame-accurately relative to the downloaded section start.
    """
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be strictly greater than start_seconds.")

    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yt-dlp is not installed. Run `pip install -e .[dev]` in your virtual environment."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    dl_start = max(0.0, start_seconds - max(0.0, margin_seconds))
    dl_end = end_seconds + max(0.0, margin_seconds)
    if video_duration is not None and video_duration > 0:
        dl_end = min(video_duration, dl_end)

    resolved_ffmpeg = ensure_binary_dir_in_path(ffmpeg_bin or "ffmpeg")
    target_template = str(output_dir / f"{section_stem}.%(ext)s")

    # Clear yt-dlp's cached FFmpegPostProcessor probe if PATH was updated after import
    if resolved_ffmpeg:
        try:
            from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor

            FFmpegPostProcessor._versions = {}
        except Exception:
            pass

    opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": target_template,
        "download_ranges": download_range_func(None, [(dl_start, dl_end)]),
        "force_keyframes_at_cuts": True,
        "overwrites": True,
    }
    if resolved_ffmpeg:
        opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        opts["cookiefile"] = str(cookies_file)

    _notify(
        progress_callback,
        f"Mengunduh potongan video HD ({dl_start:.1f}s - {dl_end:.1f}s) tanpa unduh video utuh...",
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        dl_info = ydl.extract_info(url.strip(), download=True)
        prepared = Path(ydl.prepare_filename(dl_info))

    for ext in ("mp4", "mkv", "webm"):
        cand = output_dir / f"{section_stem}.{ext}"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand, dl_start

    if prepared.is_file():
        return prepared, dl_start

    raise FileNotFoundError(f"yt-dlp section download did not produce a file in {output_dir}")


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
        is_audio_only=False,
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
        is_audio_only=False,
    )
