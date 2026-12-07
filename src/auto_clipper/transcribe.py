"""Local speech-to-text transcription using `faster-whisper` (Silero VAD + word timestamps).

Decodes audio via FFmpeg into a 16 kHz mono WAV and feeds a `float32` NumPy array
directly to `WhisperModel.transcribe(...)`, completely bypassing `PyAV` (`av.open`)
so newer PyAV versions (>= 19) cannot break transcription with `metadata_errors`.
"""

from __future__ import annotations

import subprocess
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from auto_clipper.config import Settings
from auto_clipper.cutter import build_audio_extract_command
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp, format_timestamp

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def load_pcm_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Read a 16-bit PCM WAV file into a normalized 1D `float32` NumPy array `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}.")
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)

    audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
    return audio


def _extract_mono_wav(video_path: Path, temp_dir: Path, settings: Settings) -> Path:
    """Extract a 16 kHz mono 16-bit PCM WAV using FFmpeg for reliable PyAV-free ASR."""
    ffmpeg_exe = settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError(
            "FFmpeg was not found in PATH and is required to decode audio for faster-whisper."
        )

    temp_dir.mkdir(parents=True, exist_ok=True)
    wav_path = temp_dir / f"{video_path.stem}_16k.wav"
    cmd = build_audio_extract_command(
        video_path,
        wav_path,
        settings,
        ffmpeg_bin_override=ffmpeg_exe,
    )
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not wav_path.is_file():
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-6:])
        raise RuntimeError(f"FFmpeg failed extracting 16 kHz WAV for transcription:\n{stderr_tail}")
    return wav_path


def transcribe_video(
    video_path: Path,
    settings: Settings,
    *,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe a video/audio file locally into timestamped segments and words."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for transcription: {video_path}")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "faster-whisper is not installed. Run `pip install -e .[dev]` in your venv."
        ) from exc

    extracted_wav: Path | None = None
    try:
        _notify(progress_callback, "Mengekstrak audio 16 kHz mono untuk transkripsi...")
        extracted_wav = _extract_mono_wav(video_path, settings.temp_dir, settings)
        audio_array = load_pcm_wav_as_float32(extracted_wav)
        total_duration = len(audio_array) / 16000.0

        _notify(
            progress_callback,
            f"Memuat model faster-whisper `{settings.whisper_model}` "
            f"(device={settings.whisper_device}, compute={settings.whisper_compute_type})...",
        )
        model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )

        _notify(
            progress_callback,
            f"Menjalankan transkripsi lokal ({format_timestamp(total_duration)}, "
            f"VAD={settings.whisper_vad_filter}, "
            f"word_timestamps={settings.whisper_word_timestamps})...",
        )
        raw_segments, info = model.transcribe(
            audio_array,
            vad_filter=settings.whisper_vad_filter,
            word_timestamps=settings.whisper_word_timestamps,
            beam_size=5,
        )

        segments: list[TranscriptSegment] = []
        last_reported_pct = -10
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue

            words: list[WordTimestamp] = []
            if settings.whisper_word_timestamps and getattr(seg, "words", None):
                for w in seg.words:
                    word_text = (w.word or "").strip()
                    if not word_text:
                        continue
                    w_start = max(0.0, float(w.start))
                    w_end = max(w_start, float(w.end))
                    words.append(WordTimestamp(start=w_start, end=w_end, word=word_text))

            seg_start = max(0.0, float(seg.start))
            seg_end = max(seg_start, float(seg.end))
            segments.append(
                TranscriptSegment(
                    start=round(seg_start, 3),
                    end=round(seg_end, 3),
                    text=text,
                    words=words,
                )
            )

            if total_duration > 60.0:
                pct = min(100, int((seg_end / total_duration) * 100))
                if pct >= last_reported_pct + 10:
                    last_reported_pct = pct
                    _notify(
                        progress_callback,
                        f"Progres Whisper: {pct}% "
                        f"({format_timestamp(seg_end)} / {format_timestamp(total_duration)}, "
                        f"{len(segments)} segmen)...",
                    )

        language = getattr(info, "language", None) or "auto"
        _notify(
            progress_callback,
            f"Transkripsi selesai ({len(segments)} segmen, bahasa terdeteksi: {language}).",
        )
        return Transcript(language=language, segments=segments)
    finally:
        if extracted_wav is not None and extracted_wav.exists():
            try:
                extracted_wav.unlink()
            except OSError:
                pass
