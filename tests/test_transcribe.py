"""Tests for PyAV-free NumPy WAV loading and faster-whisper transcription."""

import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from auto_clipper.config import Settings
from auto_clipper.transcribe import load_pcm_wav_as_float32, transcribe_video


def _write_test_wav(path: Path, sample_rate: int = 16000, seconds: float = 1.0) -> None:
    samples = (np.sin(np.linspace(0, 20, int(sample_rate * seconds))) * 16000).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def test_load_pcm_wav_as_float32_normalizes_range(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    _write_test_wav(wav_path)

    arr = load_pcm_wav_as_float32(wav_path)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert len(arr) == 16000
    assert float(np.max(np.abs(arr))) <= 1.0


def test_transcribe_video_feeds_numpy_array_bypassing_pyav(monkeypatch, tmp_path: Path) -> None:
    video_path = tmp_path / "demo.m4a"
    video_path.write_bytes(b"fake-audio")
    wav_path = tmp_path / "demo_16k.wav"
    _write_test_wav(wav_path)

    monkeypatch.setattr("auto_clipper.transcribe._extract_mono_wav", lambda *_a, **_kw: wav_path)

    received_inputs: list[object] = []

    class FakeWhisperModel:
        def __init__(self, *_a, **_kw):
            pass

        def transcribe(self, audio, **_kw):
            received_inputs.append(audio)
            seg = SimpleNamespace(
                start=0.0,
                end=1.0,
                text="Halo dunia",
                words=[
                    SimpleNamespace(start=0.0, end=0.4, word="Halo"),
                    SimpleNamespace(start=0.5, end=1.0, word="dunia"),
                ],
            )
            return [seg], SimpleNamespace(language="id")

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel),
    )

    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = transcribe_video(video_path, settings)

    assert len(received_inputs) == 1
    assert isinstance(received_inputs[0], np.ndarray)
    assert received_inputs[0].dtype == np.float32
    assert transcript.language == "id"
    assert transcript.segments[0].text == "Halo dunia"
    assert len(transcript.segments[0].words) == 2


def test_transcribe_video_chunks_long_audio_and_offsets_timestamps(
    monkeypatch, tmp_path: Path
) -> None:
    video_path = tmp_path / "long_stream.m4a"
    video_path.write_bytes(b"fake")
    wav_path = tmp_path / "long_stream_16k.wav"
    _write_test_wav(wav_path, seconds=5.0)

    monkeypatch.setattr("auto_clipper.transcribe._extract_mono_wav", lambda *_a, **_kw: wav_path)

    chunk_lengths: list[int] = []

    class ChunkFakeWhisper:
        def __init__(self, *_a, **_kw):
            pass

        def transcribe(self, audio, **_kw):
            chunk_lengths.append(len(audio))
            seg = SimpleNamespace(
                start=0.5,
                end=1.5,
                text=f"Chunk {len(chunk_lengths)}",
                words=[SimpleNamespace(start=0.5, end=1.0, word="Word")],
            )
            return [seg], SimpleNamespace(language="en")

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=ChunkFakeWhisper),
    )

    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = transcribe_video(video_path, settings, chunk_seconds=2.0)

    # 5 seconds split into 2s + 2s + 1s = 3 chunks
    assert len(chunk_lengths) == 3
    assert [s.start for s in transcript.segments] == [0.5, 2.5, 4.5]
    assert [s.words[0].start for s in transcript.segments] == [0.5, 2.5, 4.5]
