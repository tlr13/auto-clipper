"""Video cutting and audio extraction powered by FFmpeg."""

from __future__ import annotations

import re
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.models import ClipCandidate, RenderedClip


def sanitize_filename(name: str, *, max_length: int = 60) -> str:
    """Convert a clip title into a cross-platform safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]+", "", name).strip()
    cleaned = re.sub(r"[\s_-]+", "_", cleaned)
    return (cleaned[:max_length].strip("_") or "clip").lower()


def build_audio_extract_command(
    video_path: Path,
    audio_output_path: Path,
    settings: Settings,
) -> list[str]:
    """Build an FFmpeg command to extract 16 kHz mono WAV for fast Whisper ASR."""
    return [
        settings.ffmpeg_bin,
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
    lead_in_seconds: float = 3.0,
) -> list[str]:
    """Build a hybrid two-pass fast + frame-accurate FFmpeg clip command.

    Uses coarse `-ss` before `-i` for fast jumping on long videos, followed by
    exact `-ss` and `-t` after `-i` to prevent frozen opening keyframes, plus
    optional EBU R128 `-14 LUFS` loudness normalization and `+faststart`.
    """
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be strictly greater than start_seconds.")

    duration = end_seconds - start_seconds
    fast_seek = max(0.0, start_seconds - max(0.0, lead_in_seconds))
    fine_seek = start_seconds - fast_seek

    cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-ss",
        f"{fast_seek:.3f}",
        "-i",
        str(video_path),
        "-ss",
        f"{fine_seek:.3f}",
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
    ]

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


def cut_clips(
    video_path: Path,
    candidates: list[ClipCandidate],
    output_dir: Path,
    settings: Settings,
) -> list[RenderedClip]:
    """Cut each selected `ClipCandidate` from `video_path` into `output_dir`.

    Planned for Phase 1 execution using `build_ffmpeg_cut_command(...)` via
    `subprocess.run(..., check=True)`.
    """
    raise NotImplementedError("FFmpeg clip execution is planned for Phase 1.")
