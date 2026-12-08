"""Audio excitement detector: loudness jumps + 2-4 kHz raised-voice energy.

Inspired by NeonClipping's audio-first hype scoring, implemented cleanly with
standard `wave` + `numpy` FFT over 16 kHz mono WAV extracted by FFmpeg.
"""

from __future__ import annotations

import subprocess
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from auto_clipper.config import Settings
from auto_clipper.cutter import build_audio_extract_command
from auto_clipper.models import ExcitementPeak

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _peaks_from_frame_features(
    db: np.ndarray,
    voice_ratio: np.ndarray,
    *,
    window_seconds: float = 1.0,
    baseline_windows: int = 120,
    top_k: int = 10,
    min_score: float = 0.45,
    min_gap_seconds: float = 20.0,
) -> list[ExcitementPeak]:
    """Select top non-overlapping excitement peaks from per-window dB & 2-4 kHz voice ratios."""
    total_frames = len(db)
    if total_frames < 3:
        return []

    jumps_db = np.zeros(total_frames, dtype=np.float64)
    for i in range(total_frames):
        lo = max(0, i - baseline_windows)
        hi = min(total_frames, i + max(5, baseline_windows // 6))
        baseline = float(np.median(db[lo:hi]))
        jumps_db[i] = max(0.0, float(db[i]) - baseline)

    jump_norm = np.clip(jumps_db / 10.0, 0.0, 1.0)
    vr_p95 = float(np.percentile(voice_ratio, 95)) or 1.0
    vr_norm = np.clip(voice_ratio / max(vr_p95, 1e-6), 0.0, 1.0)

    active_mask = db > (float(np.percentile(db, 25)) + 3.0)
    combined = np.where(active_mask, 0.65 * jump_norm + 0.35 * vr_norm, 0.0)

    if total_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        combined = np.convolve(combined, kernel, mode="same")

    ranked_indices = np.argsort(combined)[::-1]
    peaks: list[ExcitementPeak] = []
    for idx in ranked_indices:
        score = float(combined[idx])
        if score < min_score:
            break
        start_t = round(idx * window_seconds, 2)
        end_t = round((idx + 1) * window_seconds, 2)
        midpoint = (start_t + end_t) / 2.0
        if all(
            abs(midpoint - ((p.start_time + p.end_time) / 2.0)) >= min_gap_seconds
            for p in peaks
        ):
            peaks.append(
                ExcitementPeak(
                    start_time=start_t,
                    end_time=end_t,
                    score=round(min(1.0, score), 3),
                    loudness_jump_db=round(float(jumps_db[idx]), 2),
                    voice_energy_ratio=round(float(voice_ratio[idx]), 3),
                )
            )
            if len(peaks) >= top_k:
                break

    peaks.sort(key=lambda p: p.start_time)
    return peaks


def score_pcm_samples(
    samples: np.ndarray,
    sample_rate: int,
    *,
    window_seconds: float = 1.0,
    baseline_windows: int = 120,
    top_k: int = 10,
    min_score: float = 0.45,
    min_gap_seconds: float = 20.0,
) -> list[ExcitementPeak]:
    """Compute loudness-jump and 2-4 kHz raised-voice excitement peaks from mono float samples."""
    frame_size = max(1, int(sample_rate * window_seconds))
    total_frames = len(samples) // frame_size
    if total_frames < 3:
        return []

    trimmed = samples[: total_frames * frame_size].reshape(total_frames, frame_size)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    band_mask = (freqs >= 2000.0) & (freqs <= 4000.0)
    speech_mask = (freqs >= 120.0) & (freqs <= 4500.0)
    voice_ratio = np.zeros(total_frames, dtype=np.float64)
    batch_size = 300
    for start_idx in range(0, total_frames, batch_size):
        end_idx = min(total_frames, start_idx + batch_size)
        batch_spec = np.abs(np.fft.rfft(trimmed[start_idx:end_idx], axis=1)) ** 2
        band_energy = np.sum(batch_spec[:, band_mask], axis=1)
        speech_energy = np.sum(batch_spec[:, speech_mask], axis=1) + 1e-12
        voice_ratio[start_idx:end_idx] = band_energy / speech_energy

    return _peaks_from_frame_features(
        db,
        voice_ratio,
        window_seconds=window_seconds,
        baseline_windows=baseline_windows,
        top_k=top_k,
        min_score=min_score,
        min_gap_seconds=min_gap_seconds,
    )


def analyze_wav_excitement(
    wav_path: Path,
    *,
    top_k: int = 10,
    min_score: float = 0.45,
    min_gap_seconds: float = 20.0,
    window_seconds: float = 1.0,
) -> list[ExcitementPeak]:
    """Stream a 16-bit PCM WAV in 5-minute blocks (<40 MB RAM) to detect excitement spikes."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_samples = wf.getnframes()
        if sampwidth != 2 or total_samples == 0 or sample_rate <= 0:
            return []

        frame_size = max(1, int(sample_rate * window_seconds))
        freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
        band_mask = (freqs >= 2000.0) & (freqs <= 4000.0)
        speech_mask = (freqs >= 120.0) & (freqs <= 4500.0)

        db_chunks: list[np.ndarray] = []
        vr_chunks: list[np.ndarray] = []
        block_windows = 300  # 5 minutes per streaming read
        read_samples = block_windows * frame_size

        while True:
            raw = wf.readframes(read_samples)
            if not raw:
                break
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if n_channels > 1:
                audio = audio.reshape(-1, n_channels).mean(axis=1)

            n_win = len(audio) // frame_size
            if n_win == 0:
                break
            block = audio[: n_win * frame_size].reshape(n_win, frame_size)
            rms = np.sqrt(np.mean(block * block, axis=1) + 1e-12)
            db_chunks.append(20.0 * np.log10(np.maximum(rms, 1e-6)))

            spec = np.abs(np.fft.rfft(block, axis=1)) ** 2
            band_energy = np.sum(spec[:, band_mask], axis=1)
            speech_energy = np.sum(spec[:, speech_mask], axis=1) + 1e-12
            vr_chunks.append(band_energy / speech_energy)

    if not db_chunks:
        return []

    return _peaks_from_frame_features(
        np.concatenate(db_chunks),
        np.concatenate(vr_chunks),
        window_seconds=window_seconds,
        top_k=top_k,
        min_score=min_score,
        min_gap_seconds=min_gap_seconds,
    )


def analyze_audio_excitement(
    media_path: Path,
    settings: Settings,
    *,
    top_k: int = 10,
    min_gap_seconds: float = 20.0,
    progress_callback: ProgressCallback | None = None,
) -> list[ExcitementPeak]:
    """Extract 16 kHz mono WAV from any video/audio file and detect excitement peaks."""
    if not media_path.is_file():
        return []

    ffmpeg_exe = settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        return []

    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    wav_path = settings.temp_dir / f"{media_path.stem}_excite_16k.wav"
    try:
        _notify(
            progress_callback,
            "Menganalisis sinyal audio excitement (lonjakan volume & teriakan 2-4 kHz)...",
        )
        cmd = build_audio_extract_command(
            media_path,
            wav_path,
            settings,
            ffmpeg_bin_override=ffmpeg_exe,
        )
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not wav_path.is_file():
            return []

        peaks = analyze_wav_excitement(
            wav_path,
            top_k=top_k,
            min_gap_seconds=min_gap_seconds,
        )
        _notify(
            progress_callback,
            f"Deteksi audio excitement selesai ({len(peaks)} momen lonjakan ditemukan).",
        )
        return peaks
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass
