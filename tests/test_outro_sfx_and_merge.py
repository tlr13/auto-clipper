from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from auto_clipper.audio_assets import StudioDefaults
from auto_clipper.config import Settings
from auto_clipper.cutter import (
    _probe_media_duration,
    apply_outro_sfx_to_video,
    concat_clips_to_compilation,
)
from auto_clipper.models import ClipCandidate, RenderOptions
from auto_clipper.styling import build_render_plan


def test_outro_sfx_model_and_defaults() -> None:
    opts = RenderOptions()
    assert opts.outro_sfx_enabled is False
    assert opts.outro_sfx_mode == "overlay"
    assert opts.outro_sfx_volume == pytest.approx(0.90)

    defaults = StudioDefaults()
    assert defaults.outro_sfx_enabled is False
    assert defaults.outro_sfx_mode == "overlay"
    assert defaults.outro_sfx_volume_pct == 90


def test_build_render_plan_outro_sfx_overlay_and_freeze(tmp_path: Path) -> None:
    sfx_path = tmp_path / "get_out.mp3"
    sfx_path.write_bytes(b"fake")
    cand = ClipCandidate(
        title="Test Clip",
        start_seconds=10.0,
        end_seconds=20.0,
        reason="Test",
        hook_score=8,
        retention_score=8,
        completeness_score=8,
    )

    overlay_opts = RenderOptions(
        layout="vertical_crop",
        outro_sfx_enabled=True,
        outro_sfx_path=sfx_path,
        outro_sfx_volume=1.1,
        outro_sfx_mode="overlay",
    )
    overlay_plan = build_render_plan(
        candidate=cand,
        options=overlay_opts,
        transcript=None,
        temp_dir=tmp_path,
        clip_index=1,
        outro_sfx_duration_seconds=1.5,
    )
    assert overlay_plan.filter_complex is not None
    assert "adelay=8500|8500:all=1[a_outro_sfx]" in overlay_plan.filter_complex
    assert "tpad=stop_mode=clone" not in overlay_plan.filter_complex
    assert overlay_plan.output_duration_seconds is None

    freeze_opts = overlay_opts.model_copy(update={"outro_sfx_mode": "append_freeze"})
    freeze_plan = build_render_plan(
        candidate=cand,
        options=freeze_opts,
        transcript=None,
        temp_dir=tmp_path,
        clip_index=1,
        outro_sfx_duration_seconds=1.5,
    )
    assert freeze_plan.filter_complex is not None
    assert "tpad=stop_mode=clone:stop_duration=1.500[vout]" in freeze_plan.filter_complex
    assert "adelay=10000|10000:all=1[a_outro_sfx]" in freeze_plan.filter_complex
    assert "duration=longest" in freeze_plan.filter_complex
    assert freeze_plan.output_duration_seconds == pytest.approx(11.5)


def test_real_ffmpeg_concat_and_outro_sfx_overlay_and_freeze(tmp_path: Path) -> None:
    cfg = Settings.load()
    ffmpeg = cfg.resolve_ffmpeg_bin() or shutil.which("ffmpeg")
    ffprobe = cfg.resolve_ffprobe_bin() or shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg/ffprobe not installed")

    clip1 = tmp_path / "clip1.mp4"
    clip2 = tmp_path / "clip2.mp4"
    sfx = tmp_path / "get_out.mp3"

    for out_p, color in ((clip1, "blue"), (clip2, "red")):
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=320x568:r=30:d=2.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=2.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out_p),
            ],
            check=True,
            capture_output=True,
        )

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=44100:duration=1.0",
            "-c:a",
            "libmp3lame",
            str(sfx),
        ],
        check=True,
        capture_output=True,
    )

    merged_overlay = tmp_path / "merged_overlay.mp4"
    concat_clips_to_compilation(
        [clip1, clip2],
        merged_overlay,
        cfg,
        temp_dir=tmp_path,
        ffmpeg_exe=ffmpeg,
    )
    apply_outro_sfx_to_video(
        merged_overlay,
        sfx,
        cfg,
        volume=1.0,
        mode="overlay",
        audio_loudnorm=False,
        ffmpeg_exe=ffmpeg,
        ffprobe_exe=ffprobe,
    )
    dur_overlay = _probe_media_duration(merged_overlay, ffprobe)
    assert 3.7 <= dur_overlay <= 4.3

    merged_freeze = tmp_path / "merged_freeze.mp4"
    shutil.copy2(merged_overlay, merged_freeze)
    # Re-create clean 4.0s merged clip then apply append_freeze (+1.0s => ~5.0s)
    concat_clips_to_compilation(
        [clip1, clip2],
        merged_freeze,
        cfg,
        temp_dir=tmp_path,
        ffmpeg_exe=ffmpeg,
    )
    apply_outro_sfx_to_video(
        merged_freeze,
        sfx,
        cfg,
        volume=1.0,
        mode="append_freeze",
        audio_loudnorm=False,
        ffmpeg_exe=ffmpeg,
        ffprobe_exe=ffprobe,
    )
    dur_freeze = _probe_media_duration(merged_freeze, ffprobe)
    assert 4.8 <= dur_freeze <= 5.4
