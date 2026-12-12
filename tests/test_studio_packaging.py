"""Unit tests for Studio FX filters, audio mix, ZIP packaging, compilation, and selective retry."""

from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

from auto_clipper.config import Settings
from auto_clipper.cutter import build_ffmpeg_cut_command
from auto_clipper.encoders import CPU_X264, resolve_video_encoder
from auto_clipper.i18n import t
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    RenderedClip,
    RenderOptions,
    SocialCaptionPack,
    Transcript,
    TranscriptSegment,
    VideoSource,
    WordTimestamp,
)
from auto_clipper.packaging import build_clips_zip_bytes, create_clips_zip
from auto_clipper.pipeline import render_manifest
from auto_clipper.styling import build_ass_script, build_layout_filter, build_render_plan


def test_resolve_video_encoder_supports_explicit_cpu_and_fallback(monkeypatch) -> None:
    assert resolve_video_encoder("ffmpeg", preference="cpu") == CPU_X264
    monkeypatch.setattr("auto_clipper.encoders._probe_encoder_works", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        "auto_clipper.encoders.detect_video_encoder",
        lambda *_a, **_kw: CPU_X264,
    )
    assert resolve_video_encoder("ffmpeg", preference="nvenc") == CPU_X264


def test_studio_square_layouts_watermark_audio_mix_and_fonts(tmp_path: Path) -> None:
    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    (fonts_dir / "Montserrat.ttf").write_bytes(b"font")

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"png")
    bgm = tmp_path / "bgm.mp3"
    bgm.write_bytes(b"mp3")
    sfx = tmp_path / "sfx.wav"
    sfx.write_bytes(b"wav")

    cand = ClipCandidate(
        title="Studio Clip",
        hook_line="Watch this!",
        start_seconds=5.0,
        end_seconds=25.0,
        reason="Great",
        hook_score=9,
    )
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=5.0,
                end=7.0,
                text="Hello world",
                words=[
                    WordTimestamp(start=5.2, end=5.8, word="Hello"),
                    WordTimestamp(start=5.9, end=6.5, word="world"),
                ],
            )
        ],
    )

    # Text watermark + entire-duration hook + custom font/case/offset
    text_wm_opts = RenderOptions(
        layout="square_crop",
        caption_style="hormozi",
        caption_font="Montserrat",
        text_case="title",
        subtitle_offset_seconds=0.25,
        show_opening_hook=True,
        hook_duration_mode="entire",
        title_prefix="🔥 ",
        watermark_enabled=True,
        watermark_type="text",
        watermark_text="@AutoClip",
        watermark_position="bottom_right",
    )
    ass = build_ass_script(
        candidate=cand, options=text_wm_opts, transcript=tr, play_res_x=1080, play_res_y=1080
    )
    assert ass is not None
    assert "Style: Karaoke,Montserrat" in ass
    assert "Style: Watermark" in ass
    assert "@AutoClip" in ass
    assert "0:00:20.00" in ass  # hook lasts entire 20s clip
    assert "Hello" in ass

    # Square blur filter + dynamic crop expression
    fc_sq, vf_sq, _ = build_layout_filter("square_blur")
    assert vf_sq is None and fc_sq is not None and "1080:1080" in fc_sq

    fc_sc, vf_sc, _ = build_layout_filter(
        "square_crop",
        dynamic_crop_x_expr="clip(iw*0.4-ow/2,0,iw-ow)",
    )
    assert fc_sc is None and vf_sc is not None
    assert "crop=1080:1080:'clip(iw*0.4-ow/2,0,iw-ow)':0" in vf_sc

    # Image watermark + BGM + Hook SFX unified filter plan & FFmpeg command
    mix_opts = RenderOptions(
        layout="vertical_blur",
        caption_style="neon",
        caption_font="Montserrat",
        watermark_enabled=True,
        watermark_type="image",
        watermark_image_path=logo,
        original_audio_volume=1.2,
        bgm_enabled=True,
        bgm_path=bgm,
        bgm_volume=0.25,
        bgm_start_offset=3.0,
        hook_sfx_enabled=True,
        hook_sfx_path=sfx,
        hook_sfx_volume=0.75,
    )
    plan = build_render_plan(
        candidate=cand,
        options=mix_opts,
        transcript=tr,
        temp_dir=tmp_path,
        clip_index=1,
        fonts_dir=fonts_dir,
        audio_loudnorm=True,
    )
    assert len(plan.extra_inputs) == 3
    assert plan.filter_complex is not None
    assert "fontsdir='" in plan.filter_complex
    assert "colorchannelmixer=aa=" in plan.filter_complex
    assert "amix=inputs=3" in plan.filter_complex
    assert plan.map_audio_label == "[aout]"

    settings = Settings.load(env_file=Path("nonexistent.env"))
    cmd = build_ffmpeg_cut_command(
        tmp_path / "src.mp4",
        tmp_path / "out.mp4",
        5.0,
        25.0,
        settings,
        filter_complex=plan.filter_complex,
        extra_inputs=plan.extra_inputs,
        map_video_label=plan.map_video_label,
        map_audio_label=plan.map_audio_label,
    )
    assert cmd.count("-i") == 4
    assert "-map" in cmd and "[aout]" in cmd
    # Must NOT pass duplicate `-af` when audio is already mapped from filter_complex
    assert "-af" not in cmd


def test_packaging_creates_zip_with_clips_captions_and_compilation(tmp_path: Path) -> None:
    mp4 = tmp_path / "clip01.mp4"
    mp4.write_bytes(b"fake-video-bytes")
    comp = tmp_path / "compilation.mp4"
    comp.write_bytes(b"fake-compilation-bytes")

    cand = ClipCandidate(
        title="Viral Moment",
        start_seconds=0.0,
        end_seconds=20.0,
        reason="Great",
        hook_score=9,
        social_caption=SocialCaptionPack(
            youtube_title="Insane Moment!",
            youtube_description="Watch this #shorts",
            tiktok_caption="Wait for it #fyp",
            reels_caption="No way! #reels",
            hashtags=["#shorts", "#viral"],
        ),
    )
    rc = RenderedClip(candidate=cand, output_path=mp4, duration_seconds=20.0)

    zip_path = create_clips_zip([rc], tmp_path / "bundle.zip", compilation_path=comp)
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "clip01.mp4" in names
        assert "clip01.caption.txt" in names
        assert "compilation.mp4" in names

    mem_bytes = build_clips_zip_bytes([rc])
    assert len(mem_bytes) > 50


def test_render_manifest_selective_retry_and_merged_compilation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    base = Settings.load(env_file=Path("nonexistent.env"))
    settings = replace(
        base,
        data_dir=tmp_path / "data",
        inputs_dir=tmp_path / "data" / "inputs",
        transcripts_dir=tmp_path / "data" / "transcripts",
        manifests_dir=tmp_path / "data" / "manifests",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
        uploads_dir=tmp_path / "data" / "uploads",
    )
    settings.ensure_directories()

    src_video = settings.inputs_dir / "src.mp4"
    src_video.write_bytes(b"video")
    tr_path = settings.transcripts_dir / "src.json"
    tr_path.write_text(Transcript(language="id", segments=[]).model_dump_json(), encoding="utf-8")

    manifest = ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(src_video),
            local_path=src_video,
            title="Demo",
            video_id="src",
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="Clip One", start_seconds=0.0, end_seconds=15.0, reason="1", hook_score=9
            ),
            ClipCandidate(
                title="Clip Two", start_seconds=20.0, end_seconds=35.0, reason="2", hook_score=8
            ),
        ],
    )

    monkeypatch.setattr("auto_clipper.pipeline.ensure_ffmpeg_available", lambda _s: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.pipeline.resolve_video_encoder",
        lambda *_a, **_kw: CPU_X264,
    )

    fail_second = [True]

    def fake_cut_single(
        _video_path,
        candidate,
        output_path,
        _cfg,
        candidate_index=None,
        **_kw,
    ):
        if candidate.title == "Clip Two" and fail_second[0]:
            raise RuntimeError("Simulated transient FFmpeg error")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        return RenderedClip(
            candidate=candidate,
            output_path=output_path,
            duration_seconds=candidate.duration_seconds,
            candidate_index=candidate_index,
        )

    monkeypatch.setattr("auto_clipper.pipeline.cut_single_clip", fake_cut_single)

    opts = RenderOptions(layout="vertical_blur")
    res1 = render_manifest(manifest, settings, render_options=opts, continue_on_error=True)
    assert len(res1.clips) == 1
    assert len(res1.failed_clips) == 1
    assert res1.failed_clips[0].candidate_index == 1

    # Retry ONLY failed index [1]
    fail_second[0] = False
    res2 = render_manifest(
        manifest,
        settings,
        render_options=opts,
        clip_indices=[1],
        continue_on_error=True,
    )
    assert len(res2.clips) == 1
    assert res2.clips[0].candidate.title == "Clip Two"
    assert not res2.failed_clips

    # Merged compilation mode
    def fake_concat(_paths, output_path, _cfg, **_kw):
        output_path.write_bytes(b"merged-mp4")
        return output_path

    monkeypatch.setattr("auto_clipper.pipeline.concat_clips_to_compilation", fake_concat)
    merged_opts = RenderOptions(
        layout="vertical_blur",
        render_mode="merged",
        compilation_title="Best Highlights",
    )
    res_merged = render_manifest(manifest, settings, render_options=merged_opts)
    assert res_merged.compilation_path is not None and res_merged.compilation_path.is_file()


def test_i18n_translations() -> None:
    assert "3" in t("render_btn", "id", count=3)
    assert "3 Selected Clips" in t("render_btn", "en", count=3)
