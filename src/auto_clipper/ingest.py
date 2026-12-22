"""Video & audio-first ingestion for YouTube/Twitch/Kick URLs and local files."""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.config import (
    ensure_binary_dir_in_path,
    resolve_binary,
    resolve_ytdlp_js_opts,
)
from auto_clipper.models import Chapter, HeatmapPoint, VideoSource

ProgressCallback = Callable[[str], None]

# Prefer HLS (m3u8) & H.264 (avc1) + anti-403 audio formats to bypass YouTube PO-Token 403 blocks
# on HTTPS format 140/251 while keeping 1080p quality and fast segment-level partial seeking.
H264_1080_FORMAT = (
    "bestvideo[height<=1080][vcodec^=avc1][protocol^=m3u8]+bestaudio[protocol^=m3u8]/"
    "bestvideo[height<=1080][protocol^=m3u8]+bestaudio[protocol^=m3u8]/"
    "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a][abr<=64]/"
    "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]/"
    "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
    "best[height<=1080][ext=mp4]/best"
)
H264_1080_DIRECT_FORMAT = (
    "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[protocol^=m3u8]/"
    "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a][abr<=64]/"
    "bestvideo[height<=1080]+bestaudio[protocol^=m3u8]/"
    "best[height<=1080]/best"
)
AUDIO_FAST_FORMAT = (
    "bestaudio[ext=m4a][abr<=64]/"
    "bestaudio[protocol^=m3u8]/"
    "bestaudio[ext=m4a]/bestaudio/best"
)
AUDIO_HLS_FORMAT = (
    "bestaudio[protocol^=m3u8]/"
    "bestaudio[ext=m4a][abr<=64]/"
    "bestaudio[ext=m4a]/bestaudio/best"
)
PROGRESSIVE_FALLBACK_FORMAT = (
    "best[height<=1080][ext=mp4]/best[height<=720][ext=mp4]/best[height<=720]/best"
)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _make_ytdlp_progress_hook(
    progress_callback: ProgressCallback | None,
    *,
    label: str = "Unduh",
    min_interval_seconds: float = 3.0,
    min_pct_step: float = 15.0,
) -> Callable[[dict[str, Any]], None]:
    """Create a throttled yt-dlp progress hook emitting `%`, MB, speed, and ETA to UI."""
    state = {"last_time": 0.0, "last_pct": -100.0}

    def _hook(data: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        status = data.get("status")
        if status != "downloading":
            return

        downloaded = float(data.get("downloaded_bytes") or 0.0)
        total = float(data.get("total_bytes") or data.get("total_bytes_estimate") or 0.0)
        speed = float(data.get("speed") or 0.0)
        eta = data.get("eta")

        now = time.monotonic()
        pct = (downloaded / total * 100.0) if total > 0 else -1.0
        time_ok = (now - state["last_time"]) >= min_interval_seconds
        pct_ok = pct >= 0 and (pct - state["last_pct"]) >= min_pct_step
        if not (time_ok or pct_ok):
            return

        state["last_time"] = now
        if pct >= 0:
            state["last_pct"] = pct

        dl_mb = downloaded / (1024 * 1024)
        speed_mb = speed / (1024 * 1024)
        parts: list[str] = []
        if pct >= 0:
            total_mb = total / (1024 * 1024)
            parts.append(f"{pct:.1f}% ({dl_mb:.1f}/{total_mb:.1f} MB)")
        else:
            parts.append(f"{dl_mb:.1f} MB")
        if speed_mb > 0:
            parts.append(f"{speed_mb:.2f} MB/s")
        if isinstance(eta, (int, float)) and eta >= 0:
            mins, secs = divmod(int(eta), 60)
            parts.append(f"ETA {mins:02d}:{secs:02d}")
        _notify(progress_callback, f"{label}: {' · '.join(parts)}")

    return _hook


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


def _extract_channel_name(info: dict[str, Any]) -> str | None:
    """Extract clean streamer/creator name from yt-dlp metadata."""
    for key in ("channel", "uploader", "creator"):
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    uploader_id = info.get("uploader_id")
    if isinstance(uploader_id, str) and uploader_id.strip():
        return uploader_id.strip().lstrip("@") or None
    return None


def _find_cached_video(output_dir: Path, video_id: str) -> Path | None:
    """Return an existing downloaded full video file matching `video_id` if present."""
    for ext in ("mp4", "mkv", "webm", "mov"):
        candidate = output_dir / f"{video_id}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _find_cached_audio(output_dir: Path, video_id: str) -> Path | None:
    """Return an existing downloaded audio-only file matching `video_id` if present."""
    for ext in ("m4a", "mp4", "webm", "opus", "mp3", "wav", "ogg", "aac"):
        candidate = output_dir / f"{video_id}_audio.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _cleanup_section_partials(output_dir: Path, section_stem: str) -> None:
    """Remove leftover partial/temp files for `section_stem` before retrying a strategy."""
    for cand in output_dir.glob(f"{section_stem}.*"):
        try:
            if cand.is_file():
                cand.unlink()
        except OSError:
            pass


def _download_with_strategies(
    yt_dlp_mod: Any,
    url: str,
    *,
    base_opts: dict[str, Any],
    strategies: list[tuple[str, dict[str, Any]]],
    output_dir: Path,
    cleanup_stem: str,
    finder: Callable[[], Path | None],
    stage_label: str,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Run yt-dlp download across ordered anti-403 strategies until a valid file is produced."""
    last_error: Exception | None = None
    for strat_idx, (strat_name, extra_opts) in enumerate(strategies, start=1):
        opts = {**base_opts, **extra_opts}
        try:
            with yt_dlp_mod.YoutubeDL(opts) as ydl:
                dl_info = ydl.extract_info(url, download=True)
                prepared = Path(ydl.prepare_filename(dl_info))

            found = finder()
            if found is not None and found.is_file() and found.stat().st_size > 0:
                return found
            if prepared.is_file() and prepared.stat().st_size > 0:
                return prepared
            mp4_guess = prepared.with_suffix(".mp4")
            if mp4_guess.is_file() and mp4_guess.stat().st_size > 0:
                return mp4_guess

            raise FileNotFoundError(f"yt-dlp finished but output was not found in {output_dir}")
        except Exception as exc:
            last_error = exc
            _cleanup_section_partials(output_dir, cleanup_stem)
            if strat_idx < len(strategies):
                next_name = strategies[strat_idx][0]
                _notify(
                    progress_callback,
                    f"{stage_label} ({strat_name}) gagal, mencoba strategi "
                    f"{strat_idx + 1}/{len(strategies)} ({next_name})...",
                )

    assert last_error is not None  # pragma: no cover
    raise RuntimeError(
        f"{stage_label} gagal setelah {len(strategies)} strategi: {last_error}"
    ) from last_error


def fetch_video_metadata(
    url: str,
    output_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoSource:
    """Fetch lightweight metadata (title, duration, chapters, heatmap) WITHOUT downloading media.

    Used by Manual Timestamp Clipping so users can load a 4-hour YouTube/Twitch/Kick replay
    in ~2 seconds and only download the exact HD clip ranges later.
    """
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
        "retries": 3,
        "fragment_retries": 3,
        **resolve_ytdlp_js_opts(),
    }
    if resolved_ffmpeg:
        base_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        base_opts["cookiefile"] = str(cookies_file)

    _notify(progress_callback, "Mengambil metadata video (tanpa unduh VOD penuh)...")
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(cleaned_url, download=False)

    if not isinstance(info, dict):
        raise RuntimeError(f"Failed to extract video metadata for URL: {cleaned_url}")

    video_id = str(info.get("id") or "remote_video")
    title = str(info.get("title") or video_id).strip()
    channel_name = _extract_channel_name(info)
    duration = float(info["duration"]) if info.get("duration") is not None else None
    chapters = parse_chapters(info.get("chapters"))
    heatmap = parse_heatmap(info.get("heatmap"))

    cached_video = _find_cached_video(output_dir, video_id)
    if cached_video is not None:
        local_path = cached_video
        is_audio_only = False
    else:
        cached_audio = _find_cached_audio(output_dir, video_id)
        local_path = cached_audio or (output_dir / f"{video_id}.remote")
        is_audio_only = True

    return VideoSource(
        source_type="youtube",
        original_input=cleaned_url,
        local_path=local_path,
        title=title,
        channel_name=channel_name,
        video_id=video_id,
        duration_seconds=duration,
        is_audio_only=is_audio_only,
        transcript_source="manual",
        chapters=chapters,
        heatmap=heatmap,
    )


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
        "retries": 3,
        "fragment_retries": 3,
        **resolve_ytdlp_js_opts(),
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
    channel_name = _extract_channel_name(info)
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
            audio_stem = f"{video_id}_audio"
            audio_strategies: list[tuple[str, dict[str, Any]]] = [
                ("Audio Ringan (M4A ≤64k / HLS)", {"format": AUDIO_FAST_FORMAT}),
                ("Audio HLS (m3u8 Anti-403)", {"format": AUDIO_HLS_FORMAT}),
                (
                    "Audio Alt Client (android_vr/mweb)",
                    {
                        "format": "bestaudio/best[height<=360]/best",
                        "extractor_args": {
                            "youtube": {"player_client": ["android_vr", "mweb", "tv"]}
                        },
                    },
                ),
                ("Audio Standar", {"format": "bestaudio[ext=m4a]/bestaudio/best"}),
            ]
            local_path = _download_with_strategies(
                yt_dlp,
                cleaned_url,
                base_opts={
                    **base_opts,
                    "outtmpl": str(output_dir / "%(id)s_audio.%(ext)s"),
                    "overwrites": True,
                    "progress_hooks": [
                        _make_ytdlp_progress_hook(progress_callback, label="Audio")
                    ],
                },
                strategies=audio_strategies,
                output_dir=output_dir,
                cleanup_stem=audio_stem,
                finder=lambda: _find_cached_audio(output_dir, video_id),
                stage_label="Unduh audio",
                progress_callback=progress_callback,
            )
            is_audio_result = True
    else:
        _notify(progress_callback, f"Mengunduh video penuh: {title}...")
        video_strategies: list[tuple[str, dict[str, Any]]] = [
            ("H.264 1080p (HLS / Anti-403)", {"format": H264_1080_FORMAT}),
            ("H.264 1080p Direct + Audio Ringan", {"format": H264_1080_DIRECT_FORMAT}),
            (
                "Alt Client (android_vr/mweb)",
                {
                    "format": PROGRESSIVE_FALLBACK_FORMAT,
                    "extractor_args": {
                        "youtube": {"player_client": ["android_vr", "mweb", "web"]}
                    },
                },
            ),
        ]
        local_path = _download_with_strategies(
            yt_dlp,
            cleaned_url,
            base_opts={
                **base_opts,
                "merge_output_format": "mp4",
                "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
                "overwrites": True,
                "progress_hooks": [
                    _make_ytdlp_progress_hook(progress_callback, label="Video penuh")
                ],
            },
            strategies=video_strategies,
            output_dir=output_dir,
            cleanup_stem=video_id,
            finder=lambda: _find_cached_video(output_dir, video_id),
            stage_label="Unduh video penuh",
            progress_callback=progress_callback,
        )
        is_audio_result = False

    if duration is None:
        duration = probe_video_duration(local_path)

    return VideoSource(
        source_type="youtube",
        original_input=cleaned_url,
        local_path=local_path,
        title=title,
        channel_name=channel_name,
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
    """Download ONLY a targeted `[start - margin, end + margin]` HD slice using resilient retries.

    Tries 3 partial-download strategies (H.264 1080p -> alt YouTube player clients ->
    progressive MP4) to survive YouTube HTTP 403 / DASH range glitches without ever
    falling back to downloading a multi-GB full VOD.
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

    common_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
        "outtmpl": target_template,
        "download_ranges": download_range_func(None, [(dl_start, dl_end)]),
        "overwrites": True,
        "retries": 3,
        "fragment_retries": 3,
        "progress_hooks": [_make_ytdlp_progress_hook(progress_callback, label="Potongan HD")],
        **resolve_ytdlp_js_opts(),
    }
    if resolved_ffmpeg:
        common_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        common_opts["cookiefile"] = str(cookies_file)

    strategies: list[tuple[str, dict[str, Any]]] = [
        (
            "H.264 1080p (HLS Anti-403)",
            {
                "format": H264_1080_FORMAT,
                "force_keyframes_at_cuts": True,
            },
        ),
        (
            "H.264 Direct + Audio HLS",
            {
                "format": H264_1080_DIRECT_FORMAT,
                "force_keyframes_at_cuts": False,
            },
        ),
        (
            "Alt Client (android_vr/mweb/tv)",
            {
                "format": H264_1080_DIRECT_FORMAT,
                "force_keyframes_at_cuts": False,
                "extractor_args": {"youtube": {"player_client": ["android_vr", "mweb", "tv"]}},
            },
        ),
        (
            "Progressive MP4 (Anti-403)",
            {
                "format": PROGRESSIVE_FALLBACK_FORMAT,
                "force_keyframes_at_cuts": False,
                "extractor_args": {"youtube": {"player_client": ["android_vr", "mweb", "web"]}},
            },
        ),
    ]

    _notify(
        progress_callback,
        f"Mengunduh potongan video HD ({dl_start:.1f}s - {dl_end:.1f}s) tanpa unduh video utuh...",
    )

    last_error: Exception | None = None
    for strat_idx, (strat_name, extra_opts) in enumerate(strategies, start=1):
        opts = {**common_opts, **extra_opts}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                dl_info = ydl.extract_info(url.strip(), download=True)
                prepared = Path(ydl.prepare_filename(dl_info))

            for ext in ("mp4", "mkv", "webm", "ts"):
                cand = output_dir / f"{section_stem}.{ext}"
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand, dl_start

            if prepared.is_file() and prepared.stat().st_size > 0:
                return prepared, dl_start

            raise FileNotFoundError(
                f"yt-dlp section download did not produce a file in {output_dir}"
            )
        except Exception as exc:
            last_error = exc
            _cleanup_section_partials(output_dir, section_stem)
            if strat_idx < len(strategies):
                next_name = strategies[strat_idx][0]
                _notify(
                    progress_callback,
                    f"Unduh parsial ({strat_name}) gagal, mencoba strategi "
                    f"{strat_idx + 1}/{len(strategies)} ({next_name})...",
                )

    assert last_error is not None  # pragma: no cover
    raise RuntimeError(
        f"Gagal mengunduh potongan parsial setelah {len(strategies)} strategi: {last_error}"
    ) from last_error


def download_audio_section(
    url: str,
    start_seconds: float,
    end_seconds: float,
    output_dir: Path,
    *,
    section_stem: str = "audio_section",
    margin_seconds: float = 2.0,
    video_duration: float | None = None,
    ffmpeg_bin: str | None = None,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Path, float]:
    """Download ONLY a tiny audio slice `[start - margin, end + margin]` for fast auto-titling."""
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

    if resolved_ffmpeg:
        try:
            from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor

            FFmpegPostProcessor._versions = {}
        except Exception:
            pass

    common_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "outtmpl": target_template,
        "download_ranges": download_range_func(None, [(dl_start, dl_end)]),
        "overwrites": True,
        "retries": 2,
        "fragment_retries": 2,
        **resolve_ytdlp_js_opts(),
    }
    if resolved_ffmpeg:
        common_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        common_opts["cookiefile"] = str(cookies_file)

    strategies: list[tuple[str, dict[str, Any]]] = [
        ("Audio HLS (m3u8 Anti-403)", {"format": AUDIO_HLS_FORMAT}),
        ("Audio Ringan (M4A ≤64k)", {"format": AUDIO_FAST_FORMAT}),
        (
            "Audio Alt Client (android_vr/mweb)",
            {
                "format": "bestaudio/best[height<=480]/best",
                "extractor_args": {"youtube": {"player_client": ["android_vr", "mweb", "tv"]}},
            },
        ),
    ]

    _notify(
        progress_callback,
        f"Mengunduh audio tipis potongan klip ({dl_start:.1f}s - {dl_end:.1f}s) "
        "untuk auto-judul...",
    )
    last_error: Exception | None = None
    for strat_idx, (strat_name, extra_opts) in enumerate(strategies, start=1):
        opts = {**common_opts, **extra_opts}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                dl_info = ydl.extract_info(url.strip(), download=True)
                prepared = Path(ydl.prepare_filename(dl_info))

            for ext in ("m4a", "mp4", "webm", "opus", "mp3", "ts", "mkv", "aac"):
                cand = output_dir / f"{section_stem}.{ext}"
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand, dl_start

            if prepared.is_file() and prepared.stat().st_size > 0:
                return prepared, dl_start

            raise FileNotFoundError(
                f"yt-dlp audio section download did not produce a file in {output_dir}"
            )
        except Exception as exc:
            last_error = exc
            _cleanup_section_partials(output_dir, section_stem)
            if strat_idx < len(strategies):
                next_name = strategies[strat_idx][0]
                _notify(
                    progress_callback,
                    f"Unduh audio tipis ({strat_name}) gagal, mencoba {next_name}...",
                )

    assert last_error is not None  # pragma: no cover
    raise RuntimeError(
        f"Gagal mengunduh audio potongan klip setelah {len(strategies)} strategi: {last_error}"
    ) from last_error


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
