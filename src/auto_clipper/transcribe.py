"""Local speech-to-text transcription using `faster-whisper` (Silero VAD + word timestamps).

Decodes audio via FFmpeg into a 16 kHz mono WAV and streams 20-minute `float32`
NumPy chunks directly into `WhisperModel.transcribe(...)`:
- Completely bypasses `PyAV` (`av.open`), preventing `metadata_errors` crashes on PyAV >= 19.
- Keeps peak STFT/Mel RAM under ~300 MB even on 6-24 hour streams (avoiding multi-GiB OOM).
"""

from __future__ import annotations

import subprocess
import wave
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from auto_clipper.config import Settings
from auto_clipper.cutter import build_audio_extract_command
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp, format_timestamp

ProgressCallback = Callable[[str], None]

DEFAULT_WHISPER_CHUNK_SECONDS = 1200.0  # 20 minutes (~0.25 GiB STFT peak RAM)


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    """Load and cache a `faster_whisper.WhisperModel` across clips in the same session."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "faster-whisper is not installed. Run `pip install -e .[dev]` in your venv."
        ) from exc
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def transcribe_clip_slice(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    time_offset_seconds: float = 0.0,
    ffmpeg_bin: str | None = None,
    task: str = "transcribe",
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe ONLY `[start_seconds, end_seconds]` of `media_path` for exact karaoke sync.

    Decodes the exact slice directly to 16 kHz mono float32 PCM via FFmpeg (zero temp WAV files)
    and emits word-level timestamps shifted by `time_offset_seconds`.
    """
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return Transcript(language="auto", segments=[])

    ffmpeg_exe = ffmpeg_bin or settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg is required to extract clip audio for subtitle sync.")

    cmd = [
        ffmpeg_exe,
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
        "16000",
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=90)
    if res.returncode != 0 or not res.stdout:
        return Transcript(language="auto", segments=[])

    audio = np.frombuffer(res.stdout, dtype=np.float32)
    if len(audio) < 800:
        return Transcript(language="auto", segments=[])

    _notify(
        progress_callback,
        f"Menyinkronkan subtitle presisi kata per kata (Whisper `{settings.whisper_model}`)...",
    )
    model = _load_whisper_model(
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
    )
    raw_segments, info = model.transcribe(
        audio,
        task=task,
        vad_filter=settings.whisper_vad_filter,
        word_timestamps=True,
        beam_size=5,
    )
    detected_lang = getattr(info, "language", None) or "auto"

    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        words: list[WordTimestamp] = []
        if getattr(seg, "words", None):
            for w in seg.words:
                w_text = (w.word or "").strip()
                if not w_text:
                    continue
                w_start = max(0.0, time_offset_seconds + float(w.start))
                w_end = max(w_start + 0.04, time_offset_seconds + float(w.end))
                words.append(
                    WordTimestamp(start=round(w_start, 3), end=round(w_end, 3), word=w_text)
                )
        seg_start = max(0.0, time_offset_seconds + float(seg.start))
        seg_end = max(seg_start, time_offset_seconds + float(seg.end))
        segments.append(
            TranscriptSegment(
                start=round(seg_start, 3),
                end=round(seg_end, 3),
                text=text,
                words=words,
            )
        )

    return Transcript(language=detected_lang, segments=segments)


def transcribe_with_groq_whisper(
    media_path: Path,
    settings: Settings,
    *,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    time_offset_seconds: float = 0.0,
    chunk_seconds: float = 1200.0,
    ffmpeg_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe media or slice via Groq Cloud Whisper (`whisper-large-v3-turbo`).

    Compresses audio to 16 kHz mono 32 kbps MP3 chunks (~4.8 MB / 20 min) so requests stay
    comfortably under Groq's 25 MB upload limit.
    """
    import requests

    api_key = settings.groq_api_key.strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY belum diisi.")
    if not media_path.is_file():
        raise FileNotFoundError(f"Media file not found for Groq Whisper: {media_path}")
    ffmpeg_exe = ffmpeg_bin or settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg diperlukan untuk mengompresi audio ke Groq Whisper.")

    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    probe_dur = 0.0
    if start_seconds is not None and end_seconds is not None:
        total_span = max(0.2, end_seconds - start_seconds)
        base_start = max(0.0, start_seconds)
    else:
        ffprobe_exe = settings.resolve_ffprobe_bin()
        if ffprobe_exe:
            try:
                out = subprocess.check_output(
                    [
                        ffprobe_exe,
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(media_path),
                    ],
                    text=True,
                    timeout=15,
                ).strip()
                probe_dur = float(out)
            except Exception:
                probe_dur = 0.0
        base_start = max(0.0, start_seconds or 0.0)
        total_span = max(0.2, (end_seconds - base_start) if end_seconds else probe_dur)

    ranges: list[tuple[float, float | None]] = []
    if total_span > chunk_seconds and probe_dur > 0.0:
        cur = base_start
        stop = base_start + total_span
        while cur < stop - 0.1:
            span = min(chunk_seconds, stop - cur)
            ranges.append((cur, span))
            cur += span
    else:
        span_opt = (end_seconds - base_start) if (end_seconds is not None) else None
        ranges.append((base_start, span_opt))

    model_name = settings.groq_whisper_model or "whisper-large-v3-turbo"
    all_segments: list[TranscriptSegment] = []
    detected_lang = "auto"

    for idx, (c_start, c_dur) in enumerate(ranges, start=1):
        mp3_path = settings.temp_dir / f"{media_path.stem}_groq_c{idx:02d}.mp3"
        try:
            cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error"]
            if c_start > 0.0:
                cmd.extend(["-ss", f"{c_start:.3f}"])
            cmd.extend(["-i", str(media_path)])
            if c_dur is not None:
                cmd.extend(["-t", f"{c_dur:.3f}"])
            cmd.extend(
                [
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "32k",
                    str(mp3_path),
                ]
            )
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if res.returncode != 0 or not mp3_path.is_file():
                raise RuntimeError("Gagal mengompresi audio MP3 untuk Groq Whisper.")

            _notify(
                progress_callback,
                f"Groq Cloud Whisper (`{model_name}`) bagian {idx}/{len(ranges)}...",
            )
            with mp3_path.open("rb") as fh:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=[
                        ("model", model_name),
                        ("response_format", "verbose_json"),
                        ("timestamp_granularities[]", "word"),
                        ("timestamp_granularities[]", "segment"),
                    ],
                    files={"file": (mp3_path.name, fh, "audio/mpeg")},
                    timeout=120,
                )
            if resp.status_code != 200:
                raise RuntimeError(f"Groq Whisper HTTP {resp.status_code}: {resp.text[:240]}")
            payload = resp.json()
            if payload.get("language") and detected_lang == "auto":
                detected_lang = str(payload["language"])

            chunk_shift = time_offset_seconds + (c_start - base_start)
            raw_words = [
                WordTimestamp(
                    start=round(max(0.0, chunk_shift + float(w.get("start", 0.0))), 3),
                    end=round(
                        max(
                            chunk_shift + float(w.get("start", 0.0)) + 0.02,
                            chunk_shift + float(w.get("end", 0.0)),
                        ),
                        3,
                    ),
                    word=str(w.get("word") or "").strip(),
                )
                for w in (payload.get("words") or [])
                if str(w.get("word") or "").strip()
            ]

            for seg in payload.get("segments") or []:
                txt = str(seg.get("text") or "").strip()
                if not txt:
                    continue
                s_abs = round(max(0.0, chunk_shift + float(seg.get("start", 0.0))), 3)
                e_abs = round(max(s_abs + 0.05, chunk_shift + float(seg.get("end", 0.0))), 3)
                seg_words = [w for w in raw_words if w.end > s_abs and w.start < e_abs]
                all_segments.append(
                    TranscriptSegment(start=s_abs, end=e_abs, text=txt, words=seg_words)
                )
        finally:
            if mp3_path.exists():
                try:
                    mp3_path.unlink()
                except OSError:
                    pass

    return Transcript(language=detected_lang, segments=all_segments)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _pcm16_bytes_to_float32(raw_bytes: bytes, n_channels: int) -> np.ndarray:
    """Convert raw 16-bit PCM bytes into normalized 1D `float32` NumPy array `[-1.0, 1.0]`."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
    return audio


def load_pcm_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Read a 16-bit PCM WAV file into a normalized 1D `float32` NumPy array `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}.")
    return _pcm16_bytes_to_float32(raw_bytes, n_channels)


def iter_wav_float32_chunks(
    wav_path: Path,
    *,
    chunk_seconds: float = DEFAULT_WHISPER_CHUNK_SECONDS,
) -> tuple[float, list[tuple[float, np.ndarray]]]:
    """Return `(total_duration_seconds, [(offset_seconds, float32_chunk), ...])`."""
    chunks: list[tuple[float, np.ndarray]] = []
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}.")

        total_duration = total_frames / float(sample_rate) if sample_rate > 0 else 0.0
        frames_per_chunk = max(sample_rate, int(sample_rate * max(1.0, chunk_seconds)))

        offset_frames = 0
        while offset_frames < total_frames:
            raw = wf.readframes(frames_per_chunk)
            if not raw:
                break
            chunk_arr = _pcm16_bytes_to_float32(raw, n_channels)
            if len(chunk_arr) > 0:
                chunks.append((offset_frames / float(sample_rate), chunk_arr))
            offset_frames += len(chunk_arr)

    return total_duration, chunks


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
    chunk_seconds: float = DEFAULT_WHISPER_CHUNK_SECONDS,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe a video/audio file locally in memory-safe chunks into timestamped segments."""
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

        with wave.open(str(extracted_wav), "rb") as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            total_frames = wf.getnframes()
            if sampwidth != 2:
                raise ValueError(
                    f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}."
                )

            total_duration = total_frames / float(sample_rate) if sample_rate > 0 else 0.0
            frames_per_chunk = max(sample_rate, int(sample_rate * max(1.0, chunk_seconds)))
            total_chunks = max(1, (total_frames + frames_per_chunk - 1) // frames_per_chunk)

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
                f"{total_chunks} bagian hemat RAM, VAD={settings.whisper_vad_filter}, "
                f"word_timestamps={settings.whisper_word_timestamps})...",
            )

            segments: list[TranscriptSegment] = []
            detected_language = "auto"
            last_reported_pct = -10
            offset_frames = 0

            for chunk_idx in range(1, total_chunks + 1):
                raw = wf.readframes(frames_per_chunk)
                if not raw:
                    break
                audio_chunk = _pcm16_bytes_to_float32(raw, n_channels)
                if len(audio_chunk) == 0:
                    continue

                chunk_offset_s = offset_frames / float(sample_rate)
                offset_frames += len(audio_chunk)

                if total_chunks > 1:
                    _notify(
                        progress_callback,
                        f"Whisper bagian {chunk_idx}/{total_chunks} "
                        f"({format_timestamp(chunk_offset_s)} - "
                        f"{format_timestamp(offset_frames / float(sample_rate))})...",
                    )

                raw_segments, info = model.transcribe(
                    audio_chunk,
                    language=None if detected_language == "auto" else detected_language,
                    vad_filter=settings.whisper_vad_filter,
                    word_timestamps=settings.whisper_word_timestamps,
                    beam_size=5,
                )

                if detected_language == "auto":
                    chunk_lang = getattr(info, "language", None)
                    if chunk_lang:
                        detected_language = chunk_lang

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
                            w_start = max(0.0, chunk_offset_s + float(w.start))
                            w_end = max(w_start, chunk_offset_s + float(w.end))
                            words.append(
                                WordTimestamp(
                                    start=round(w_start, 3),
                                    end=round(w_end, 3),
                                    word=word_text,
                                )
                            )

                    seg_start = max(0.0, chunk_offset_s + float(seg.start))
                    seg_end = max(seg_start, chunk_offset_s + float(seg.end))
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
                                f"({format_timestamp(seg_end)} / "
                                f"{format_timestamp(total_duration)}, "
                                f"{len(segments)} segmen)...",
                            )

        _notify(
            progress_callback,
            f"Transkripsi selesai ({len(segments)} segmen, bahasa terdeteksi: "
            f"{detected_language}).",
        )
        return Transcript(language=detected_language, segments=segments)
    finally:
        if extracted_wav is not None and extracted_wav.exists():
            try:
                extracted_wav.unlink()
            except OSError:
                pass
