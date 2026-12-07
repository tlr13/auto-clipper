"""Local speech-to-text transcription using `faster-whisper` (Silero VAD + word timestamps)."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.cutter import build_audio_extract_command
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _extract_mono_wav(video_path: Path, temp_dir: Path, settings: Settings) -> Path | None:
    """Extract a 16 kHz mono WAV for cleaner, faster Whisper inference if FFmpeg exists."""
    ffmpeg_exe = settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        return None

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
        return None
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
        audio_input = extracted_wav or video_path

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
            f"Menjalankan transkripsi lokal (VAD={settings.whisper_vad_filter}, "
            f"word_timestamps={settings.whisper_word_timestamps})...",
        )
        raw_segments, info = model.transcribe(
            str(audio_input),
            vad_filter=settings.whisper_vad_filter,
            word_timestamps=settings.whisper_word_timestamps,
            beam_size=5,
        )

        segments: list[TranscriptSegment] = []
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
