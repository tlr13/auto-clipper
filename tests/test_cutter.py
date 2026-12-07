"""Tests for FFmpeg command builder and filename sanitization."""

from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.cutter import (
    build_audio_extract_command,
    build_ffmpeg_cut_command,
    sanitize_filename,
)


def test_sanitize_filename() -> None:
    assert sanitize_filename("Rahasia Viral #1! (2026)") == "rahasia_viral_1_2026"
    assert sanitize_filename("!!!") == "clip"


def test_build_ffmpeg_cut_command_uses_two_pass_seeking_and_loudnorm() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_ffmpeg_cut_command(
        Path("input.mp4"),
        Path("out.mp4"),
        start_seconds=100.0,
        end_seconds=135.5,
        settings=settings,
        lead_in_seconds=3.0,
    )
    # Coarse seek before -i (97.000), fine seek after -i (3.000), exact duration (35.500)
    input_idx = cmd.index("-i")
    assert cmd[input_idx - 2 : input_idx] == ["-ss", "97.000"]
    assert cmd[input_idx + 2 : input_idx + 6] == ["-ss", "3.000", "-t", "35.500"]
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in cmd
    assert "+faststart" in cmd


def test_build_audio_extract_command() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_audio_extract_command(Path("in.mp4"), Path("out.wav"), settings)
    assert "-vn" in cmd
    assert "16000" in cmd
    assert "pcm_s16le" in cmd
