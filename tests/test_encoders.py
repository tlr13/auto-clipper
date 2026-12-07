"""Tests for FFmpeg hardware encoder detection and safe CPU fallback."""

from types import SimpleNamespace

from auto_clipper.encoders import CPU_X264, detect_video_encoder


def test_detect_video_encoder_prefers_working_hardware(monkeypatch) -> None:
    detect_video_encoder.cache_clear()

    def fake_run(cmd, **_kwargs):
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=" V..... h264_nvenc  NVIDIA NVENC")
        if "h264_nvenc" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="failed")

    monkeypatch.setattr("auto_clipper.encoders.subprocess.run", fake_run)
    spec = detect_video_encoder("fake_ffmpeg_hw", prefer_hardware=True)
    assert spec.name == "h264_nvenc"
    assert spec.is_hardware is True


def test_detect_video_encoder_falls_back_to_cpu_when_probe_fails(monkeypatch) -> None:
    detect_video_encoder.cache_clear()

    def fake_run(cmd, **_kwargs):
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=" V..... h264_nvenc")
        return SimpleNamespace(returncode=1, stdout="", stderr="No NVENC device")

    monkeypatch.setattr("auto_clipper.encoders.subprocess.run", fake_run)
    spec = detect_video_encoder("fake_ffmpeg_cpu", prefer_hardware=True)
    assert spec == CPU_X264
    assert spec.is_hardware is False
