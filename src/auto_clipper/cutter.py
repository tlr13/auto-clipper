"""Video cutting and audio extraction powered by FFmpeg."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from auto_clipper.config import Settings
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
    lead_in_seconds: float = 3.0,
    ffmpeg_bin_override: str | None = None,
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
        ffmpeg_bin_override or settings.ffmpeg_bin,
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
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[RenderedClip]:
    """Cut each selected `ClipCandidate` from `video_path` into `output_dir` via FFmpeg."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found for cutting: {video_path}")

    ffmpeg_exe = ensure_ffmpeg_available(settings)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [clip for clip in candidates if clip.selected]
    rendered: list[RenderedClip] = []

    for idx, candidate in enumerate(selected, start=1):
        slug = sanitize_filename(candidate.title)
        output_path = output_dir / f"{video_path.stem}_clip{idx:02d}_{slug}.mp4"
        cmd = build_ffmpeg_cut_command(
            video_path,
            output_path,
            candidate.start_seconds,
            candidate.end_seconds,
            settings,
            ffmpeg_bin_override=ffmpeg_exe,
        )

        _notify(
            progress_callback,
            f"Merender klip {idx}/{len(selected)}: {candidate.title} "
            f"({candidate.start_seconds:.1f}s - {candidate.end_seconds:.1f}s)...",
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

        rendered.append(
            RenderedClip(
                candidate=candidate,
                output_path=output_path,
                duration_seconds=round(candidate.duration_seconds, 3),
            )
        )

    _notify(progress_callback, f"Selesai merender {len(rendered)} klip ke `{output_dir.name}/`.")
    return rendered
