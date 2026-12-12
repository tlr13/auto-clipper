"""FFmpeg hardware H.264 encoder detection with safe fallback to CPU `libx264`."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import lru_cache

from auto_clipper.models import HardwareEncoderChoice


@dataclass(frozen=True)
class VideoEncoderSpec:
    """Resolved FFmpeg video encoder and its quality/speed flags."""

    name: str
    is_hardware: bool
    ffmpeg_args: tuple[str, ...]


CPU_X264 = VideoEncoderSpec(
    name="libx264",
    is_hardware=False,
    ffmpeg_args=("-c:v", "libx264", "-preset", "fast", "-crf", "22"),
)

_HW_CANDIDATES: tuple[VideoEncoderSpec, ...] = (
    VideoEncoderSpec(
        name="h264_nvenc",
        is_hardware=True,
        ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"),
    ),
    VideoEncoderSpec(
        name="h264_qsv",
        is_hardware=True,
        ffmpeg_args=("-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "23"),
    ),
    VideoEncoderSpec(
        name="h264_amf",
        is_hardware=True,
        ffmpeg_args=("-c:v", "h264_amf", "-quality", "balanced", "-qp_i", "22", "-qp_p", "22"),
    ),
)

_ENCODER_BY_PREFERENCE: dict[str, VideoEncoderSpec] = {
    "nvenc": _HW_CANDIDATES[0],
    "qsv": _HW_CANDIDATES[1],
    "amf": _HW_CANDIDATES[2],
    "cpu": CPU_X264,
}


def _probe_encoder_works(ffmpeg_exe: str, spec: VideoEncoderSpec) -> bool:
    """Run a tiny 0.1s synthetic encode to verify GPU driver & encoder actually work."""
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=24",
        "-pix_fmt",
        "yuv420p",
        *spec.ffmpeg_args,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=8)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache(maxsize=8)
def detect_video_encoder(ffmpeg_exe: str, *, prefer_hardware: bool = True) -> VideoEncoderSpec:
    """Detect the fastest working H.264 encoder for `ffmpeg_exe`, cached per binary."""
    if not prefer_hardware:
        return CPU_X264

    try:
        listed = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=8,
        )
        available_text = listed.stdout if listed.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return CPU_X264

    for candidate in _HW_CANDIDATES:
        if candidate.name in available_text and _probe_encoder_works(ffmpeg_exe, candidate):
            return candidate

    return CPU_X264


def resolve_video_encoder(
    ffmpeg_exe: str,
    *,
    preference: HardwareEncoderChoice = "auto",
    prefer_hardware: bool = True,
) -> VideoEncoderSpec:
    """Resolve an explicit encoder preference (`nvenc`/`qsv`/`amf`/`cpu`) or auto-detect."""
    if preference == "cpu":
        return CPU_X264
    if preference == "auto":
        return detect_video_encoder(ffmpeg_exe, prefer_hardware=prefer_hardware)

    requested = _ENCODER_BY_PREFERENCE.get(preference)
    if requested is not None and _probe_encoder_works(ffmpeg_exe, requested):
        return requested
    return detect_video_encoder(ffmpeg_exe, prefer_hardware=prefer_hardware)
