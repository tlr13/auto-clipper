"""Royalty-free procedural BGM/Hook-SFX generator and persistent Studio default preferences."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import Final

import numpy as np
from pydantic import BaseModel, Field

from auto_clipper.models import HookBannerStyle, HookDurationMode, OutroSfxMode, WatermarkPosition

SAMPLE_RATE: Final[int] = 44100
AUDIO_EXTENSIONS: Final[frozenset[str]] = frozenset({".mp3", ".wav", ".m4a", ".ogg", ".flac"})

DEFAULT_BGM_FILENAME: Final[str] = "bgm_chill_lofi.mp3"
DEFAULT_SFX_FILENAME: Final[str] = "sfx_hook_whoosh_pop.mp3"

BUNDLED_BGM_CATALOG: Final[dict[str, str]] = {
    "bgm_chill_lofi.mp3": "🎵 Chill Lo-Fi Rhodes (Bawaan · Bebas Copyright)",
    "bgm_hype_pulse.mp3": "🔥 Hype Streamer Beat (Bawaan · Bebas Copyright)",
    "bgm_tension_cinematic.mp3": "🎬 Cinematic Tension (Bawaan · Bebas Copyright)",
}

BUNDLED_SFX_CATALOG: Final[dict[str, str]] = {
    "sfx_hook_whoosh_pop.mp3": "⚡ Studio Whoosh + Pop (Bawaan · 0.0 dtk)",
    "sfx_hook_chime_pop.mp3": "✨ Crisp Pop Chime (Bawaan · 0.0 dtk)",
}


class StudioDefaults(BaseModel):
    """Persistent user defaults for Hook Banner, BGM, Hook SFX, and Watermark."""

    show_opening_hook: bool = True
    hook_banner_style: HookBannerStyle = "white_pill"
    hook_duration_mode: HookDurationMode = "timed"
    opening_hook_seconds: float = Field(default=4.5, ge=2.0, le=10.0)
    title_font: str = "Inter"
    title_font_size: int = Field(default=0, ge=0, le=120)
    title_y_percent: int = Field(default=0, ge=0, le=80)
    bgm_enabled: bool = True
    bgm_filename: str = DEFAULT_BGM_FILENAME
    bgm_volume_pct: int = Field(default=16, ge=0, le=100)
    bgm_start_offset: float = Field(default=0.0, ge=0.0)
    hook_sfx_enabled: bool = True
    sfx_filename: str = DEFAULT_SFX_FILENAME
    hook_sfx_volume_pct: int = Field(default=65, ge=0, le=100)
    outro_sfx_enabled: bool = False
    outro_sfx_filename: str = ""
    outro_sfx_volume_pct: int = Field(default=90, ge=0, le=150)
    outro_sfx_mode: OutroSfxMode = "overlay"
    enable_word_alignment: bool = True
    watermark_enabled: bool = False
    watermark_text: str = ""
    watermark_position: WatermarkPosition = "top_right"


def load_studio_defaults(prefs_path: Path) -> StudioDefaults:
    """Load persisted `StudioDefaults` from JSON, falling back cleanly to Saran #1 defaults."""
    if prefs_path.is_file():
        try:
            return StudioDefaults.model_validate_json(prefs_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return StudioDefaults()


def save_studio_defaults(defaults: StudioDefaults, prefs_path: Path) -> Path:
    """Persist `StudioDefaults` JSON to disk."""
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(defaults.model_dump_json(indent=2), encoding="utf-8")
    return prefs_path


def _note_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _apply_loop_crossfade(stereo: np.ndarray, fade_seconds: float = 0.08) -> np.ndarray:
    """Apply smooth edge fades so `-stream_loop -1` never clicks at loop boundaries."""
    n = stereo.shape[0]
    fade_n = max(1, min(n // 8, int(SAMPLE_RATE * fade_seconds)))
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
    out = stereo.copy()
    out[:fade_n] *= ramp
    out[-fade_n:] *= ramp[::-1]
    return out


def _synth_chill_lofi() -> np.ndarray:
    """Synthesize a warm 16-second 80 BPM Lo-Fi Rhodes loop (Am9 -> Fmaj7 -> Cmaj7 -> G6)."""
    bpm = 80.0
    beat_s = 60.0 / bpm
    bar_s = 4.0 * beat_s
    total_s = 4.0 * bar_s  # 12.0s? No, 80 BPM -> 1 beat = 0.75s, 4 bars = 12.0s -> 8 bars = 24.0s
    total_s = 8.0 * bar_s
    n_samples = int(round(total_s * SAMPLE_RATE))
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # 4-bar jazz/lo-fi chord progression repeated twice with gentle variation
    chords = [
        (45, [57, 60, 64, 67, 71]),  # Am9
        (41, [53, 57, 60, 64, 67]),  # Fmaj9
        (48, [55, 60, 64, 67, 71]),  # Cmaj7
        (43, [55, 59, 62, 64, 69]),  # G6/9
    ] * 2

    rng = np.random.default_rng(1301)

    for bar_idx, (bass_midi, notes) in enumerate(chords):
        bar_start = int(round(bar_idx * bar_s * SAMPLE_RATE))
        bar_len = int(round(bar_s * SAMPLE_RATE))
        if bar_start + bar_len > n_samples:
            bar_len = n_samples - bar_start
        t = np.arange(bar_len, dtype=np.float32) / SAMPLE_RATE

        # Warm electric-piano Rhodes chord (soft attack + silky decay + slight stereo detune)
        attack = np.minimum(1.0, t / 0.045)
        decay = np.exp(-t * 0.72)
        env = attack * decay * 0.14
        for note_idx, midi in enumerate(notes):
            f = _note_hz(midi)
            detune = 0.35 if note_idx % 2 == 0 else -0.35
            tone_l = np.sin(2.0 * math.pi * f * t) + 0.22 * np.sin(2.0 * math.pi * (2.0 * f) * t)
            tone_r = np.sin(2.0 * math.pi * (f + detune) * t) + 0.22 * np.sin(
                2.0 * math.pi * (2.0 * (f + detune)) * t
            )
            pan = 0.38 + 0.06 * note_idx
            left[bar_start : bar_start + bar_len] += tone_l * env * (1.0 - pan * 0.25)
            right[bar_start : bar_start + bar_len] += tone_r * env * (0.75 + pan * 0.25)

        # Deep warm sine sub-bass on beat 1 and beat 3.5
        bass_f = _note_hz(bass_midi)
        bass_env = np.minimum(1.0, t / 0.03) * np.exp(-t * 1.1) * 0.28
        bass = np.sin(2.0 * math.pi * bass_f * t) * bass_env
        left[bar_start : bar_start + bar_len] += bass
        right[bar_start : bar_start + bar_len] += bass

        # Soft lo-fi kick on beats 1 and 3, plus gentle brushed shaker on off-beats
        for beat_offset in (0.0, 2.0, 2.75):
            k_start = bar_start + int(round(beat_offset * beat_s * SAMPLE_RATE))
            k_len = min(int(0.14 * SAMPLE_RATE), n_samples - k_start)
            if k_len <= 0:
                continue
            kt = np.arange(k_len, dtype=np.float32) / SAMPLE_RATE
            phase = 2.0 * math.pi * (46.0 * kt + 65.0 * (1.0 - np.exp(-kt * 28.0)) / 28.0)
            kick = np.sin(phase) * np.exp(-kt * 22.0) * (0.34 if beat_offset != 2.75 else 0.18)
            left[k_start : k_start + k_len] += kick
            right[k_start : k_start + k_len] += kick

        for sub_beat in range(8):
            h_start = bar_start + int(round((sub_beat * 0.5) * beat_s * SAMPLE_RATE))
            h_len = min(int(0.045 * SAMPLE_RATE), n_samples - h_start)
            if h_len <= 0:
                continue
            ht = np.arange(h_len, dtype=np.float32) / SAMPLE_RATE
            noise = rng.standard_normal(h_len).astype(np.float32)
            # Simple 1-pole high-pass difference for soft airy brush
            brush = np.diff(noise, prepend=0.0) * np.exp(-ht * 68.0)
            amp = 0.035 if sub_beat % 2 == 1 else 0.018
            left[h_start : h_start + h_len] += brush * amp
            right[h_start : h_start + h_len] += brush * amp * 0.92

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak) * 0.85
    return _apply_loop_crossfade(stereo, fade_seconds=0.10)


def _synth_hype_pulse() -> np.ndarray:
    """Synthesize an energetic 16-second 120 BPM streamer/gaming groove loop (Dm)."""
    bpm = 120.0
    beat_s = 60.0 / bpm  # 0.5s
    bar_s = 4.0 * beat_s  # 2.0s
    total_s = 8.0 * bar_s  # 16.0s
    n_samples = int(round(total_s * SAMPLE_RATE))
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    progression = [
        (38, [62, 65, 69]),  # Dm
        (34, [58, 62, 65]),  # Bb
        (36, [60, 64, 67]),  # C
        (33, [57, 60, 64]),  # Am
    ] * 2
    rng = np.random.default_rng(1302)

    for bar_idx, (bass_midi, triad) in enumerate(progression):
        bar_start = int(round(bar_idx * bar_s * SAMPLE_RATE))
        bar_len = min(int(round(bar_s * SAMPLE_RATE)), n_samples - bar_start)
        t = np.arange(bar_len, dtype=np.float32) / SAMPLE_RATE

        # Soft dark pad bed
        pad_env = np.minimum(1.0, t / 0.08) * np.exp(-t * 0.45) * 0.11
        for i, midi in enumerate(triad):
            f = _note_hz(midi)
            left[bar_start : bar_start + bar_len] += np.sin(2.0 * math.pi * f * t) * pad_env
            right[bar_start : bar_start + bar_len] += (
                np.sin(2.0 * math.pi * (f + 0.5 * (i - 1)) * t) * pad_env
            )

        # Rhythmic 808 sub-bass pulse on beats 0, 1.5, 2.5
        bass_f = _note_hz(bass_midi)
        for offset_b, dur_b in ((0.0, 0.9), (1.5, 0.7), (2.5, 0.9)):
            b_start = bar_start + int(round(offset_b * beat_s * SAMPLE_RATE))
            b_len = min(int(round(dur_b * beat_s * SAMPLE_RATE)), n_samples - b_start)
            if b_len <= 0:
                continue
            bt = np.arange(b_len, dtype=np.float32) / SAMPLE_RATE
            b_env = np.minimum(1.0, bt / 0.012) * np.exp(-bt * 4.2) * 0.36
            b_sig = (
                np.sin(2.0 * math.pi * bass_f * bt)
                + 0.25 * np.sin(2.0 * math.pi * (2.0 * bass_f) * bt)
            ) * b_env
            left[b_start : b_start + b_len] += b_sig
            right[b_start : b_start + b_len] += b_sig

        # Crisp four-on-the-floor soft kick + off-beat hats
        for beat in range(4):
            k_start = bar_start + int(round(beat * beat_s * SAMPLE_RATE))
            k_len = min(int(0.11 * SAMPLE_RATE), n_samples - k_start)
            if k_len > 0:
                kt = np.arange(k_len, dtype=np.float32) / SAMPLE_RATE
                phase = 2.0 * math.pi * (50.0 * kt + 85.0 * (1.0 - np.exp(-kt * 36.0)) / 36.0)
                kick = np.sin(phase) * np.exp(-kt * 26.0) * 0.38
                left[k_start : k_start + k_len] += kick
                right[k_start : k_start + k_len] += kick

            h_start = bar_start + int(round((beat + 0.5) * beat_s * SAMPLE_RATE))
            h_len = min(int(0.04 * SAMPLE_RATE), n_samples - h_start)
            if h_len > 0:
                ht = np.arange(h_len, dtype=np.float32) / SAMPLE_RATE
                noise = rng.standard_normal(h_len).astype(np.float32)
                hat = np.diff(noise, prepend=0.0) * np.exp(-ht * 75.0) * 0.055
                left[h_start : h_start + h_len] += hat
                right[h_start : h_start + h_len] += hat * 0.9

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak) * 0.85
    return _apply_loop_crossfade(stereo, fade_seconds=0.08)


def _synth_tension_cinematic() -> np.ndarray:
    """Synthesize a 24-second atmospheric suspense/story bed (Cm -> Ab -> Fm -> G)."""
    total_s = 24.0
    n_samples = int(round(total_s * SAMPLE_RATE))
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    chords = [
        (36, [48, 55, 63]),  # Cm
        (32, [44, 51, 60]),  # Ab
        (29, [41, 48, 56]),  # Fm
        (31, [43, 50, 55]),  # G5
    ]
    seg_s = total_s / len(chords)

    for idx, (drone_midi, pad_notes) in enumerate(chords):
        start = int(round(idx * seg_s * SAMPLE_RATE))
        length = min(int(round(seg_s * SAMPLE_RATE)), n_samples - start)
        t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
        # Smooth slow swell envelope
        env = np.sin(math.pi * (t / seg_s)) ** 0.65

        drone_f = _note_hz(drone_midi)
        drone = np.sin(2.0 * math.pi * drone_f * t) * (0.28 + 0.12 * env)
        left[start : start + length] += drone
        right[start : start + length] += drone

        for n_i, midi in enumerate(pad_notes):
            f = _note_hz(midi)
            lfo = 1.0 + 0.15 * np.sin(2.0 * math.pi * (0.25 + 0.08 * n_i) * t)
            left[start : start + length] += np.sin(2.0 * math.pi * f * t) * env * lfo * 0.14
            right[start : start + length] += (
                np.sin(2.0 * math.pi * (f + 0.45) * t) * env * lfo * 0.14
            )

    # Subtle heartbeat low pulse every 1.5s
    for beat_t in np.arange(0.0, total_s, 1.5):
        for sub_offset, amp in ((0.0, 0.34), (0.26, 0.20)):
            p_start = int(round((beat_t + sub_offset) * SAMPLE_RATE))
            p_len = min(int(0.18 * SAMPLE_RATE), n_samples - p_start)
            if p_len <= 0:
                continue
            pt = np.arange(p_len, dtype=np.float32) / SAMPLE_RATE
            pulse = np.sin(2.0 * math.pi * (52.0 * pt)) * np.exp(-pt * 18.0) * amp
            left[p_start : p_start + p_len] += pulse
            right[p_start : p_start + p_len] += pulse

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak) * 0.85
    return _apply_loop_crossfade(stereo, fade_seconds=0.25)


def _synth_whoosh_pop() -> np.ndarray:
    """Synthesize a crisp 0.50s studio air whoosh + warm attention-grabbing pop SFX."""
    total_s = 0.50
    n_samples = int(round(total_s * SAMPLE_RATE))
    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(1303)

    # Soft rising filtered whoosh from 0.00s to 0.26s
    noise = rng.standard_normal(n_samples).astype(np.float32)
    # 5-tap moving smoothing for velvety air texture
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    smooth_noise = np.convolve(noise, kernel, mode="same")
    whoosh_env = np.exp(-(((t - 0.16) / 0.085) ** 2)) * 0.35
    whoosh = smooth_noise * whoosh_env

    # Crisp warm pop at t = 0.18s (pitch drop 520 Hz -> 140 Hz)
    pop = np.zeros(n_samples, dtype=np.float32)
    pop_start = int(0.16 * SAMPLE_RATE)
    pt = np.arange(n_samples - pop_start, dtype=np.float32) / SAMPLE_RATE
    pop_phase = 2.0 * math.pi * (140.0 * pt + 380.0 * (1.0 - np.exp(-pt * 34.0)) / 34.0)
    pop[pop_start:] = np.sin(pop_phase) * np.exp(-pt * 22.0) * 0.78

    # Subtle bright sparkle overtone at pop transient
    sparkle = np.zeros(n_samples, dtype=np.float32)
    sparkle[pop_start:] = np.sin(2.0 * math.pi * 1320.0 * pt) * np.exp(-pt * 32.0) * 0.18

    mono = whoosh + pop + sparkle
    peak = float(np.max(np.abs(mono))) or 1.0
    mono = (mono / peak) * 0.88
    stereo = np.stack([mono, mono], axis=1)
    return _apply_loop_crossfade(stereo, fade_seconds=0.015)


def _synth_chime_pop() -> np.ndarray:
    """Synthesize a clean 0.45s two-note pop chime attention grabber (C5 -> G5)."""
    total_s = 0.45
    n_samples = int(round(total_s * SAMPLE_RATE))
    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE

    n1_f = _note_hz(72)  # C5
    n2_f = _note_hz(79)  # G5

    sig = (
        np.sin(2.0 * math.pi * n1_f * t) * np.minimum(1.0, t / 0.006) * np.exp(-t * 14.0) * 0.55
    )
    offset = int(0.085 * SAMPLE_RATE)
    t2 = np.arange(n_samples - offset, dtype=np.float32) / SAMPLE_RATE
    sig[offset:] += (
        (
            np.sin(2.0 * math.pi * n2_f * t2)
            + 0.25 * np.sin(2.0 * math.pi * (2.0 * n2_f) * t2)
        )
        * np.minimum(1.0, t2 / 0.006)
        * np.exp(-t2 * 10.5)
        * 0.65
    )

    peak = float(np.max(np.abs(sig))) or 1.0
    sig = (sig / peak) * 0.86
    stereo = np.stack([sig, sig], axis=1)
    return _apply_loop_crossfade(stereo, fade_seconds=0.012)


def _encode_stereo_to_file(
    stereo: np.ndarray,
    output_path: Path,
    *,
    ffmpeg_bin: str | None = None,
    eq_filter: str = "",
) -> Path:
    """Write stereo float32 PCM `[-1, 1]` to MP3 via FFmpeg (or WAV fallback if FFmpeg missing)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype("<i2")

    if ffmpeg_bin and output_path.suffix.lower() == ".mp3":
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
        ]
        if eq_filter:
            cmd.extend(["-af", eq_filter])
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "128k", str(output_path)])
        res = subprocess.run(
            cmd,
            input=pcm16.tobytes(),
            capture_output=True,
            check=False,
            timeout=30,
        )
        if res.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            return output_path

    # Pure-Python WAV fallback (zero external binary required)
    wav_target = (
        output_path if output_path.suffix.lower() == ".wav" else output_path.with_suffix(".wav")
    )
    with wave.open(str(wav_target), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return wav_target


def ensure_default_audio_assets(
    audio_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
) -> dict[str, Path]:
    """Ensure built-in royalty-free BGM & Hook SFX files exist in `audio_dir` (idempotent)."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "bgm_chill_lofi.mp3",
            _synth_chill_lofi,
            "highpass=f=45,lowpass=f=2400,volume=0.85",
        ),
        (
            "bgm_hype_pulse.mp3",
            _synth_hype_pulse,
            "highpass=f=40,lowpass=f=3200,volume=0.85",
        ),
        (
            "bgm_tension_cinematic.mp3",
            _synth_tension_cinematic,
            "highpass=f=40,lowpass=f=1800,volume=0.82",
        ),
        (
            "sfx_hook_whoosh_pop.mp3",
            _synth_whoosh_pop,
            "highpass=f=60,lowpass=f=8500",
        ),
        (
            "sfx_hook_chime_pop.mp3",
            _synth_chime_pop,
            "highpass=f=100,lowpass=f=9000",
        ),
    ]

    ready: dict[str, Path] = {}
    for filename, synth_fn, eq_filter in specs:
        target = audio_dir / filename
        wav_alt = target.with_suffix(".wav")
        if target.is_file() and target.stat().st_size > 0:
            ready[filename] = target
            continue
        if ffmpeg_bin is None and wav_alt.is_file() and wav_alt.stat().st_size > 0:
            ready[filename] = wav_alt
            continue
        produced = _encode_stereo_to_file(
            synth_fn(),
            target,
            ffmpeg_bin=ffmpeg_bin,
            eq_filter=eq_filter,
        )
        ready[filename] = produced
    return ready


def list_available_bgm(audio_dir: Path, uploads_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return selectable BGM tracks `(path, label)` from bundled `assets/audio/` and `uploads/`."""
    items: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    if audio_dir.is_dir():
        # Bundled presets first in deterministic display order
        for filename, label in BUNDLED_BGM_CATALOG.items():
            cand = audio_dir / filename
            if not cand.is_file():
                cand = cand.with_suffix(".wav")
            if cand.is_file() and cand.stat().st_size > 0:
                items.append((cand, label))
                seen.add(cand.resolve())
        # Any additional custom BGM files placed in `assets/audio/`
        for path in sorted(audio_dir.iterdir()):
            if (
                path.is_file()
                and path.suffix.lower() in AUDIO_EXTENSIONS
                and not path.name.lower().startswith("sfx_")
                and path.resolve() not in seen
            ):
                items.append((path, f"🎼 {path.stem} (assets/audio)"))
                seen.add(path.resolve())

    if uploads_dir is not None and uploads_dir.is_dir():
        for path in sorted(
            uploads_dir.iterdir(),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            if (
                path.is_file()
                and path.suffix.lower() in AUDIO_EXTENSIONS
                and path.name.lower().startswith("bgm_")
                and path.resolve() not in seen
            ):
                clean_name = path.name[4:]
                items.append((path, f"📁 Upload: {clean_name}"))
                seen.add(path.resolve())

    return items


def list_available_sfx(audio_dir: Path, uploads_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Return selectable Hook SFX files `(path, label)` from bundled `assets/audio/` & uploads."""
    items: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    if audio_dir.is_dir():
        for filename, label in BUNDLED_SFX_CATALOG.items():
            cand = audio_dir / filename
            if not cand.is_file():
                cand = cand.with_suffix(".wav")
            if cand.is_file() and cand.stat().st_size > 0:
                items.append((cand, label))
                seen.add(path_res := cand.resolve())
                _ = path_res
        for path in sorted(audio_dir.iterdir()):
            if (
                path.is_file()
                and path.suffix.lower() in AUDIO_EXTENSIONS
                and path.name.lower().startswith("sfx_")
                and path.resolve() not in seen
            ):
                items.append((path, f"⚡ {path.stem} (assets/audio)"))
                seen.add(path.resolve())

    if uploads_dir is not None and uploads_dir.is_dir():
        for path in sorted(
            uploads_dir.iterdir(),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            if (
                path.is_file()
                and path.suffix.lower() in AUDIO_EXTENSIONS
                and path.name.lower().startswith("sfx_")
                and path.resolve() not in seen
            ):
                clean_name = path.name[4:]
                items.append((path, f"📁 Upload: {clean_name}"))
                seen.add(path.resolve())

    return items
