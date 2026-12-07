"""Tests for audio excitement detection (loudness jumps + 2-4 kHz raised voice)."""

import numpy as np

from auto_clipper.excitement import score_pcm_samples


def test_score_pcm_samples_detects_loud_high_pitch_spike() -> None:
    sr = 16000
    duration = 60
    t = np.linspace(0, duration, sr * duration, endpoint=False, dtype=np.float32)

    # Quiet low-frequency speech baseline (250 Hz)
    audio = 0.03 * np.sin(2 * np.pi * 250 * t)

    # Loud raised-voice scream spike at seconds 30-33 (2800 Hz + strong amplitude)
    spike_start = 30 * sr
    spike_end = 33 * sr
    audio[spike_start:spike_end] += 0.6 * np.sin(2 * np.pi * 2800 * t[spike_start:spike_end])

    peaks = score_pcm_samples(audio, sr, top_k=5, min_score=0.4, min_gap_seconds=15.0)
    assert len(peaks) >= 1
    assert any(28.0 <= p.start_time <= 34.0 for p in peaks)
    top_peak = max(peaks, key=lambda p: p.score)
    assert top_peak.loudness_jump_db > 6.0
    assert top_peak.voice_energy_ratio > 0.5
