"""Tests for royalty-free bundled BGM/SFX synthesis and persistent Studio defaults."""

from __future__ import annotations

from pathlib import Path

from auto_clipper.audio_assets import (
    BUNDLED_BGM_CATALOG,
    BUNDLED_SFX_CATALOG,
    DEFAULT_BGM_FILENAME,
    DEFAULT_SFX_FILENAME,
    ensure_default_audio_assets,
    list_available_bgm,
    list_available_sfx,
    load_studio_defaults,
    save_studio_defaults,
)


def test_studio_defaults_enable_bigger_hook_bgm_and_sfx_out_of_the_box(tmp_path: Path) -> None:
    prefs_path = tmp_path / "studio_defaults.json"
    defaults = load_studio_defaults(prefs_path)

    assert defaults.show_opening_hook is True
    assert defaults.hook_banner_style == "white_pill"
    assert defaults.title_font == "Inter"
    assert defaults.bgm_enabled is True
    assert defaults.bgm_filename == DEFAULT_BGM_FILENAME
    assert 10 <= defaults.bgm_volume_pct <= 25
    assert defaults.hook_sfx_enabled is True
    assert defaults.sfx_filename == DEFAULT_SFX_FILENAME

    # Round-trip save & reload
    custom = defaults.model_copy(
        update={
            "bgm_volume_pct": 12,
            "watermark_enabled": True,
            "watermark_text": "@MyChannel",
            "hook_duration_mode": "entire",
            "title_y_percent": 40,
        }
    )
    save_studio_defaults(custom, prefs_path)
    reloaded = load_studio_defaults(prefs_path)
    assert reloaded.bgm_volume_pct == 12
    assert reloaded.watermark_enabled is True
    assert reloaded.watermark_text == "@MyChannel"
    assert reloaded.hook_duration_mode == "entire"
    assert reloaded.title_y_percent == 40


def test_ensure_default_audio_assets_and_catalog_listing(tmp_path: Path) -> None:
    audio_dir = tmp_path / "assets" / "audio"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True)

    # Pure-Python WAV fallback (no FFmpeg required)
    ready = ensure_default_audio_assets(audio_dir, ffmpeg_bin=None)
    assert set(ready.keys()) == set(BUNDLED_BGM_CATALOG.keys()) | set(BUNDLED_SFX_CATALOG.keys())
    for path in ready.values():
        assert path.is_file()
        assert path.stat().st_size > 10_000

    # Custom user uploads appear alongside bundled presets
    custom_bgm = uploads_dir / "bgm_my_track.mp3"
    custom_bgm.write_bytes(b"fake-bgm")
    custom_sfx = uploads_dir / "sfx_boom.wav"
    custom_sfx.write_bytes(b"fake-sfx")

    bgm_list = list_available_bgm(audio_dir, uploads_dir)
    sfx_list = list_available_sfx(audio_dir, uploads_dir)
    assert len(bgm_list) == len(BUNDLED_BGM_CATALOG) + 1
    assert len(sfx_list) == len(BUNDLED_SFX_CATALOG) + 1
    assert any(p == custom_bgm for p, _ in bgm_list)
    assert any(p == custom_sfx for p, _ in sfx_list)
