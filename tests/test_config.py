"""Tests for portable project configuration."""

from pathlib import Path

from auto_clipper.config import PROJECT_ROOT, Settings


def test_settings_resolve_paths_relative_to_project_root(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")

    settings = Settings.load(env_file=Path("nonexistent.env"))

    assert settings.project_root == PROJECT_ROOT
    assert settings.inputs_dir == PROJECT_ROOT / "data" / "inputs"
    assert settings.transcripts_dir == PROJECT_ROOT / "data" / "transcripts"
    assert settings.manifests_dir == PROJECT_ROOT / "data" / "manifests"
    assert settings.outputs_dir == PROJECT_ROOT / "data" / "outputs"
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.whisper_vad_filter is True
    assert settings.whisper_word_timestamps is True
    assert settings.audio_loudnorm is True
    assert settings.safe_social_captions is True

    monkeypatch.setenv("SAFE_SOCIAL_CAPTIONS", "false")
    disabled_settings = Settings.load(env_file=Path("nonexistent.env"))
    assert disabled_settings.safe_social_captions is False
