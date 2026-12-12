"""Acoustic pause snapping for clean clip edges (8 kHz mono RMS silence detection)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 8000
FRAME_SECONDS = 0.02
SEARCH_SECONDS = 0.35
MIN_PAUSE_FRAMES = 3  # 60 ms of quiet audio counts as a genuine pause
QUIET_RATIO = 0.25  # Quiet = below 25% of the clip's median RMS loudness
MIN_CLIP_AFTER_TRIM = 3.0


def read_clip_rms_frames(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    ffmpeg_bin: str = "ffmpeg",
    sample_rate: int = SAMPLE_RATE,
    frame_seconds: float = FRAME_SECONDS,
) -> list[float]:
    """Decode a slice of `media_path` to 8 kHz mono PCM and return per-frame RMS amplitudes."""
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return []

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []

    if res.returncode != 0 or not res.stdout:
        return []

    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
    samples_per_frame = max(1, int(sample_rate * frame_seconds))
    usable = (len(pcm) // samples_per_frame) * samples_per_frame
    if usable == 0:
        return []

    frames = pcm[:usable].reshape(-1, samples_per_frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return rms.tolist()


def _find_quiet_runs(
    values: list[float],
    threshold: float,
    start_idx: int,
    end_idx: int,
    *,
    min_frames: int = MIN_PAUSE_FRAMES,
) -> list[tuple[int, int]]:
    """Return `[a, b)` index runs of consecutive quiet frames inside `[start_idx, end_idx)`."""
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx in range(start_idx, end_idx):
        if values[idx] <= threshold:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            if idx - run_start >= min_frames:
                runs.append((run_start, idx))
            run_start = None
    if run_start is not None and end_idx - run_start >= min_frames:
        runs.append((run_start, end_idx))
    return runs


def compute_pause_trims(
    rms: list[float],
    *,
    frame_seconds: float = FRAME_SECONDS,
    search_seconds: float = SEARCH_SECONDS,
    min_pause_frames: int = MIN_PAUSE_FRAMES,
    quiet_ratio: float = QUIET_RATIO,
    min_clip_after_trim: float = MIN_CLIP_AFTER_TRIM,
) -> tuple[float, float]:
    """Compute `(trim_start_seconds, trim_end_seconds)` to snap clip edges onto nearby pauses.

    Only trims inward (non-negative offsets) so the rendered clip starts right before speech
    and stops cleanly right after speech without stray edge syllables.
    """
    if len(rms) < 10:
        return 0.0, 0.0

    ordered = sorted(rms)
    median = ordered[len(ordered) // 2]
    if median <= 0.0:
        return 0.0, 0.0

    threshold = median * quiet_ratio
    total = len(rms)
    window = max(min_pause_frames, int(round(search_seconds / frame_seconds)))
    window = min(window, total // 3)
    if window < min_pause_frames:
        return 0.0, 0.0

    trim_start = 0.0
    head_runs = _find_quiet_runs(rms, threshold, 0, window, min_frames=min_pause_frames)
    if head_runs:
        _a, b = head_runs[-1]
        # Keep 1 quiet frame right before speech starts so the first consonant is never clipped
        trim_start = max(0, b - 1) * frame_seconds

    trim_end = 0.0
    tail_start = max(window, total - window)
    tail_runs = _find_quiet_runs(rms, threshold, tail_start, total, min_frames=min_pause_frames)
    if tail_runs:
        a, _b = tail_runs[0]
        # Keep 1 quiet frame after speech ends so the final syllable decays naturally
        end_frame = min(total, a + 1)
        trim_end = max(0, total - end_frame) * frame_seconds

    clip_duration = total * frame_seconds
    if clip_duration - (trim_start + trim_end) < min_clip_after_trim:
        return 0.0, 0.0

    return round(trim_start, 3), round(trim_end, 3)


def snap_clip_edges_to_audio_pause(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    ffmpeg_bin: str = "ffmpeg",
    search_seconds: float = SEARCH_SECONDS,
) -> tuple[float, float]:
    """Return acoustically refined `(new_start, new_end)` snapped to nearby audio pauses."""
    rms = read_clip_rms_frames(
        media_path,
        start_seconds,
        end_seconds,
        ffmpeg_bin=ffmpeg_bin,
    )
    if not rms:
        return start_seconds, end_seconds

    trim_start, trim_end = compute_pause_trims(rms, search_seconds=search_seconds)
    if trim_start <= 0.0 and trim_end <= 0.0:
        return start_seconds, end_seconds

    new_start = round(start_seconds + trim_start, 3)
    new_end = round(end_seconds - trim_end, 3)
    if new_end - new_start < MIN_CLIP_AFTER_TRIM:
        return start_seconds, end_seconds
    return new_start, new_end
