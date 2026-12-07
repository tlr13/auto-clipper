"""Tests for FFmpeg command builder, execution, and filename sanitization."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_clipper.config import Settings
from auto_clipper.cutter import (
    build_audio_extract_command,
    build_ffmpeg_cut_command,
    cut_clips,
    sanitize_filename,
)
from auto_clipper.encoders import CPU_X264
from auto_clipper.models import ClipCandidate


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
    input_idx = cmd.index("-i")
    assert cmd[input_idx - 2 : input_idx] == ["-ss", "97.000"]
    assert cmd[input_idx + 2 : input_idx + 6] == ["-ss", "3.000", "-t", "35.500"]
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in cmd
    assert "+faststart" in cmd


def test_build_ffmpeg_cut_command_uses_exact_pts0_seek_with_filters() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_ffmpeg_cut_command(
        Path("input.mp4"),
        Path("out.mp4"),
        start_seconds=947.81,
        end_seconds=964.36,
        settings=settings,
        video_filter="ass='cap.ass'",
    )
    input_idx = cmd.index("-i")
    # Single exact input seek before -i, no secondary -ss after -i (keeps ASS at PTS=0.000)
    assert cmd[input_idx - 2 : input_idx] == ["-ss", "947.810"]
    assert "-ss" not in cmd[input_idx + 1 :]
    assert cmd[input_idx + 2 : input_idx + 4] == ["-t", "16.550"]


def test_build_audio_extract_command() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_audio_extract_command(Path("in.mp4"), Path("out.wav"), settings)
    assert "-vn" in cmd
    assert "16000" in cmd
    assert "pcm_s16le" in cmd


def test_cut_clips_renders_only_selected_candidates(monkeypatch, tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"video")
    out_dir = tmp_path / "outputs"

    settings = Settings.load(env_file=Path("nonexistent.env"))
    monkeypatch.setattr("auto_clipper.cutter.ensure_ffmpeg_available", lambda _s: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.cutter.detect_video_encoder",
        lambda _exe, prefer_hardware=True: CPU_X264,
    )

    invoked_cmds: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        invoked_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"rendered-clip")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("auto_clipper.cutter.subprocess.run", fake_run)

    candidates = [
        ClipCandidate(
            title="Approved Clip",
            start_seconds=5.0,
            end_seconds=25.0,
            reason="Great",
            hook_score=9,
            selected=True,
        ),
        ClipCandidate(
            title="Skipped Clip",
            start_seconds=30.0,
            end_seconds=55.0,
            reason="Skip me",
            hook_score=5,
            selected=False,
        ),
    ]

    rendered = cut_clips(source_video, candidates, out_dir, settings)
    assert len(invoked_cmds) == 1
    assert len(rendered) == 1
    assert rendered[0].output_path.name == "source_clip01_approved_clip.mp4"
    assert rendered[0].duration_seconds == 20.0


def test_cut_clips_raises_helpful_error_when_ffmpeg_fails(monkeypatch, tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"video")
    settings = Settings.load(env_file=Path("nonexistent.env"))
    monkeypatch.setattr("auto_clipper.cutter.ensure_ffmpeg_available", lambda _s: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.cutter.detect_video_encoder",
        lambda _exe, prefer_hardware=True: CPU_X264,
    )
    monkeypatch.setattr(
        "auto_clipper.cutter.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="Invalid codec"),
    )

    with pytest.raises(RuntimeError, match="FFmpeg failed"):
        cut_clips(
            source_video,
            [
                ClipCandidate(
                    title="Broken",
                    start_seconds=1.0,
                    end_seconds=20.0,
                    reason="Test",
                    hook_score=8,
                )
            ],
            tmp_path / "out",
            settings,
        )
