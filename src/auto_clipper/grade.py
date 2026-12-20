"""Data-driven per-clip color grading, creative presets, & automatic HDR->SDR tone mapping.

Adopted and adapted for cross-platform safety from `browser-use/video-use` (`helpers/grade.py`
and `helpers/render.py`):
- Detects PQ (`smpte2084`) and HLG (`arib-std-b67`) HDR streams via `ffprobe` and converts them
  cleanly to Rec.709 SDR (`zscale + tonemap=hable`) so social uploads never look washed/blown out.
- Computes 8-bit/10-bit bit-depth-normalized `signalstats` (`YAVG`, `YMIN`, `YMAX`, `SATAVG`) to
  generate bounded (±8%) corrective per-clip `eq` filters without over-grading skin tones.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from auto_clipper.models import ColorGradePreset
from auto_clipper.styling import escape_ffmpeg_filter_path

HDR_TRANSFERS: frozenset[str] = frozenset({"smpte2084", "arib-std-b67"})

HDR_TO_SDR_TONEMAP_FILTER = (
    "zscale=t=linear:npl=100,"
    "format=gbrpf32le,"
    "zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,"
    "format=yuv420p"
)

COLOR_GRADE_PRESETS: dict[ColorGradePreset, str] = {
    "none": "",
    "auto": "__AUTO__",
    "subtle": "eq=contrast=1.03:saturation=0.98",
    "neutral_punch": (
        "eq=contrast=1.06:brightness=0.0:saturation=1.0,"
        "curves=master='0/0 0.25/0.23 0.75/0.77 1/1'"
    ),
    "warm_cinematic": (
        "eq=contrast=1.12:brightness=-0.02:saturation=0.88,"
        "colorbalance="
        "rs=0.02:gs=0.0:bs=-0.03:"
        "rm=0.04:gm=0.01:bm=-0.02:"
        "rh=0.08:gh=0.02:bh=-0.05,"
        "curves=master='0/0 0.25/0.22 0.75/0.78 1/1'"
    ),
}


def is_hdr_source(video_path: Path, *, ffprobe_bin: str | None = None) -> bool:
    """Return True if `video_path` uses an HDR transfer function (HDR10 PQ or iPhone HLG)."""
    if not video_path.is_file():
        return False
    probe_exe = ffprobe_bin or "ffprobe"
    try:
        res = subprocess.run(
            [
                probe_exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_transfer",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0 and res.stdout.strip().lower() in HDR_TRANSFERS
    except OSError:
        return False


def analyze_clip_color_stats(
    video_path: Path,
    start_seconds: float,
    duration_seconds: float,
    *,
    n_samples: int = 10,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, float]:
    """Sample frames via FFmpeg `signalstats` and return bit-depth-normalized luma/saturation."""
    neutral = {"y_mean": 0.50, "y_range": 0.72, "sat_mean": 0.25}
    if not video_path.is_file() or duration_seconds <= 0.05:
        return neutral

    sample_fps = max(0.5, min(n_samples / max(duration_seconds, 0.2), 10.0))
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", delete=False) as tf:
        meta_path = Path(tf.name)

    try:
        escaped_meta = escape_ffmpeg_filter_path(meta_path)
        vf = f"fps={sample_fps:.2f},signalstats,metadata=print:file='{escaped_meta}'"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-nostats",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration_seconds:.3f}",
            "-vf",
            vf,
            "-an",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not meta_path.is_file():
            return neutral

        y_avgs: list[float] = []
        y_mins: list[float] = []
        y_maxs: list[float] = []
        sat_avgs: list[float] = []
        bit_depth = 8

        def _parse_val(line: str) -> float | None:
            try:
                return float(line.rsplit("=", 1)[1].strip())
            except (ValueError, IndexError):
                return None

        for raw_line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if "lavfi.signalstats.YBITDEPTH=" in line:
                val = _parse_val(line)
                if val is not None and val >= 8:
                    bit_depth = int(val)
            elif "lavfi.signalstats.YAVG=" in line:
                val = _parse_val(line)
                if val is not None:
                    y_avgs.append(val)
            elif "lavfi.signalstats.YMIN=" in line:
                val = _parse_val(line)
                if val is not None:
                    y_mins.append(val)
            elif "lavfi.signalstats.YMAX=" in line:
                val = _parse_val(line)
                if val is not None:
                    y_maxs.append(val)
            elif "lavfi.signalstats.SATAVG=" in line:
                val = _parse_val(line)
                if val is not None:
                    sat_avgs.append(val)

        if not y_avgs:
            return neutral

        max_val = float((1 << bit_depth) - 1)
        y_mean = (sum(y_avgs) / len(y_avgs)) / max_val
        y_range = (
            ((sum(y_maxs) / len(y_maxs)) - (sum(y_mins) / len(y_mins))) / max_val
            if (y_maxs and y_mins)
            else 0.70
        )
        sat_mean = ((sum(sat_avgs) / len(sat_avgs)) / max_val) if sat_avgs else 0.25
        return {
            "y_mean": round(y_mean, 4),
            "y_range": round(max(0.0, y_range), 4),
            "sat_mean": round(sat_mean, 4),
        }
    except OSError:
        return neutral
    finally:
        meta_path.unlink(missing_ok=True)


def compute_auto_grade_filter(stats: dict[str, float]) -> str:
    """Compute a bounded, clean corrective FFmpeg `eq=` filter from normalized color stats."""
    y_mean = float(stats.get("y_mean", 0.50))
    y_range = float(stats.get("y_range", 0.72))
    sat_mean = float(stats.get("sat_mean", 0.25))

    # Contrast: gently punch up flat indoor/podcast footage without crushing blacks
    if y_range < 0.65:
        t = max(0.0, min(1.0, (y_range - 0.50) / 0.15))
        contrast_adj = 1.08 - 0.05 * t
    else:
        contrast_adj = 1.03

    # Gamma: gently lift dark footage, tiny pullback if bright/overexposed
    if y_mean < 0.42:
        t = max(0.0, min(1.0, (y_mean - 0.30) / 0.12))
        gamma_adj = 1.10 - 0.08 * t
    elif y_mean > 0.60:
        gamma_adj = 0.97
    else:
        gamma_adj = 1.00

    # Saturation: modest lift if washed out, tiny pullback if already oversaturated
    if sat_mean < 0.18:
        sat_adj = 1.04
    elif sat_mean > 0.38:
        sat_adj = 0.96
    else:
        sat_adj = 0.98

    contrast_adj = max(0.94, min(1.08, contrast_adj))
    gamma_adj = max(0.94, min(1.10, gamma_adj))
    sat_adj = max(0.94, min(1.06, sat_adj))

    parts: list[str] = []
    if abs(contrast_adj - 1.0) > 0.005:
        parts.append(f"contrast={contrast_adj:.3f}")
    if abs(gamma_adj - 1.0) > 0.005:
        parts.append(f"gamma={gamma_adj:.3f}")
    if abs(sat_adj - 1.0) > 0.005:
        parts.append(f"saturation={sat_adj:.3f}")
    return f"eq={':'.join(parts)}" if parts else ""


def resolve_video_pre_filter(
    video_path: Path,
    start_seconds: float,
    duration_seconds: float,
    *,
    color_grade: ColorGradePreset = "none",
    auto_hdr_tonemap: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str | None = None,
) -> str:
    """Resolve optional `[HDR->SDR tonemap, color grade]` FFmpeg pre-filter string for a clip."""
    chain: list[str] = []
    if auto_hdr_tonemap and is_hdr_source(video_path, ffprobe_bin=ffprobe_bin):
        chain.append(HDR_TO_SDR_TONEMAP_FILTER)

    if color_grade == "auto":
        stats = analyze_clip_color_stats(
            video_path,
            start_seconds,
            duration_seconds,
            ffmpeg_bin=ffmpeg_bin,
        )
        auto_flt = compute_auto_grade_filter(stats)
        if auto_flt:
            chain.append(auto_flt)
    elif color_grade != "none":
        preset_flt = COLOR_GRADE_PRESETS.get(color_grade, "")
        if preset_flt:
            chain.append(preset_flt)

    return ",".join(chain)
