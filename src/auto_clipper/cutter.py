"""Video cutting, hardware-accelerated encoding, and audio extraction powered by FFmpeg."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.encoders import CPU_X264, detect_video_encoder
from auto_clipper.models import ClipCandidate, RenderedClip

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def sanitize_filename(name: str, *, max_length: int = 60) -> str:
    """Convert a clip title into a cross-platform safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]+", "", name).strip()
    cleaned = re.sub(r"[\s_-]+", "_", cleaned)
    return (cleaned[:max_length].strip("_") or "clip").lower()


def ensure_ffmpeg_available(settings: Settings) -> str:
    """Resolve the FFmpeg executable or raise an actionable error if missing."""
    resolved = settings.resolve_ffmpeg_bin()
    if not resolved:
        raise RuntimeError(
            "FFmpeg was not found in PATH. Install FFmpeg (Windows: `winget install Gyan.FFmpeg`, "
            "macOS: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`) and restart your "
            "terminal, or set `FFMPEG_BIN` in `.env`."
        )
    return resolved


def build_audio_extract_command(
    video_path: Path,
    audio_output_path: Path,
    settings: Settings,
    *,
    ffmpeg_bin_override: str | None = None,
) -> list[str]:
    """Build an FFmpeg command to extract 16 kHz mono WAV for fast Whisper ASR."""
    return [
        ffmpeg_bin_override or settings.ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_output_path),
    ]


def build_ffmpeg_cut_command(
    video_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    lead_in_seconds: float | None = None,
    ffmpeg_bin_override: str | None = None,
    video_encoder_args: tuple[str, ...] | list[str] | None = None,
    video_filter: str | None = None,
    filter_complex: str | None = None,
    map_video_label: str = "[vout]",
) -> list[str]:
    """Build a fast, frame-accurate FFmpeg clip command with exact subtitle PTS alignment.

    When burning `.ass` overlays (`filter_complex`/`video_filter`), uses input `-ss`
    directly (`lead_in_seconds=0`) during transcode so FFmpeg resets PTS to `0.000`
    before `libass` evaluates timestamps—keeping karaoke & hook banners 100% in sync.
    """
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be strictly greater than start_seconds.")

    has_video_filters = bool(filter_complex or video_filter)
    effective_lead_in = (
        (0.0 if has_video_filters else 3.0) if lead_in_seconds is None else lead_in_seconds
    )

    duration = end_seconds - start_seconds
    fast_seek = max(0.0, start_seconds - max(0.0, effective_lead_in))
    fine_seek = start_seconds - fast_seek
    encoder_args = list(video_encoder_args) if video_encoder_args else list(CPU_X264.ffmpeg_args)

    cmd = [
        ffmpeg_bin_override or settings.ffmpeg_bin,
        "-y",
        "-ss",
        f"{fast_seek:.3f}",
        "-i",
        str(video_path),
    ]
    if fine_seek > 0.0:
        cmd.extend(["-ss", f"{fine_seek:.3f}"])
    cmd.extend(["-t", f"{duration:.3f}"])

    if filter_complex:
        cmd.extend(["-filter_complex", filter_complex, "-map", map_video_label, "-map", "0:a?"])
    elif video_filter:
        cmd.extend(["-vf", video_filter])

    cmd.extend(encoder_args)
    cmd.extend(["-pix_fmt", "yuv420p"])

    if settings.audio_loudnorm:
        cmd.extend(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"])

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def cut_single_clip(
    video_path: Path,
    candidate: ClipCandidate,
    output_path: Path,
    settings: Settings,
    *,
    start_override: float | None = None,
    end_override: float | None = None,
    video_filter: str | None = None,
    filter_complex: str | None = None,
    map_video_label: str = "[vout]",
    ffmpeg_exe: str | None = None,
    encoder_args: tuple[str, ...] | None = None,
) -> RenderedClip:
    """Render a single clip via FFmpeg, validating exit code and output file existence."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found for cutting: {video_path}")

    resolved_ffmpeg = ffmpeg_exe or ensure_ffmpeg_available(settings)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active_encoder_args = encoder_args
    if active_encoder_args is None:
        spec = detect_video_encoder(
            resolved_ffmpeg,
            prefer_hardware=settings.use_hardware_encoder,
        )
        active_encoder_args = spec.ffmpeg_args

    start_s = candidate.start_seconds if start_override is None else start_override
    end_s = candidate.end_seconds if end_override is None else end_override

    cmd = build_ffmpeg_cut_command(
        video_path,
        output_path,
        start_s,
        end_s,
        settings,
        ffmpeg_bin_override=resolved_ffmpeg,
        video_encoder_args=active_encoder_args,
        video_filter=video_filter,
        filter_complex=filter_complex,
        map_video_label=map_video_label,
    )

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(
            f"FFmpeg failed while rendering clip '{candidate.title}' "
            f"(exit code {result.returncode}):\n{stderr_tail}"
        )
    if not output_path.is_file():
        raise RuntimeError(f"FFmpeg completed but output clip is missing: {output_path}")

    return RenderedClip(
        candidate=candidate,
        output_path=output_path,
        duration_seconds=round(candidate.duration_seconds, 3),
    )


def cut_clips(
    video_path: Path,
    candidates: list[ClipCandidate],
    output_dir: Path,
    settings: Settings,
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[RenderedClip]:
    """Cut each selected `ClipCandidate` from `video_path` into `output_dir` via FFmpeg."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found for cutting: {video_path}")

    ffmpeg_exe = ensure_ffmpeg_available(settings)
    encoder_spec = detect_video_encoder(
        ffmpeg_exe,
        prefer_hardware=settings.use_hardware_encoder,
    )
    _notify(
        progress_callback,
        f"Encoder FFmpeg aktif: `{encoder_spec.name}` "
        f"({'GPU hardware' if encoder_spec.is_hardware else 'CPU'})",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [clip for clip in candidates if clip.selected]
    rendered: list[RenderedClip] = []

    for idx, candidate in enumerate(selected, start=1):
        slug = sanitize_filename(candidate.title)
        output_path = output_dir / f"{video_path.stem}_clip{idx:02d}_{slug}.mp4"
        _notify(
            progress_callback,
            f"Merender klip {idx}/{len(selected)}: {candidate.title} "
            f"({candidate.start_seconds:.1f}s - {candidate.end_seconds:.1f}s)...",
        )
        rendered.append(
            cut_single_clip(
                video_path,
                candidate,
                output_path,
                settings,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
            )
        )

    _notify(progress_callback, f"Selesai merender {len(rendered)} klip ke `{output_dir.name}/`.")
    return rendered
