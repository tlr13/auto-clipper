"""Comprehensive tests for PodclipX-inspired upgrades & inline manual Subtitle Editor."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper import (
    analyze,
    diagnostics,
    nle_export,
    pipeline,
    profiles,
    styling,
    subtitles,
    transcribe,
    translate,
)
from auto_clipper.config import Settings
from auto_clipper.face_track import FaceDetection, decide_framing_from_frame_faces
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    ExcitementPeak,
    HeatmapPoint,
    RenderedClip,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    VideoSource,
    WordTimestamp,
)
from auto_clipper.packaging import create_clips_zip


def _sample_manifest(tmp_path: Path) -> ClipManifest:
    tr_path = tmp_path / "pod.json"
    tr = Transcript(
        language="id",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=20.0,
                text="Tunggu dulu ini plot twist gila banget!",
                words=[
                    WordTimestamp(start=10.0, end=11.0, word="Tunggu"),
                    WordTimestamp(start=11.0, end=12.0, word="dulu"),
                    WordTimestamp(start=12.0, end=13.5, word="ini"),
                    WordTimestamp(start=13.5, end=16.0, word="plot"),
                    WordTimestamp(start=16.0, end=18.0, word="twist"),
                    WordTimestamp(start=18.0, end=20.0, word="gila"),
                ],
                translation_en="Hold on this plot twist is wild!",
            ),
            TranscriptSegment(
                start=20.0,
                end=32.0,
                text="Serius kamu gak nyangka kan?",
                words=[
                    WordTimestamp(start=20.0, end=22.0, word="Serius"),
                    WordTimestamp(start=22.0, end=24.0, word="kamu"),
                    WordTimestamp(start=24.0, end=26.5, word="gak"),
                    WordTimestamp(start=26.5, end=29.0, word="nyangka"),
                    WordTimestamp(start=29.0, end=32.0, word="kan?"),
                ],
                translation_en="Seriously you did not expect that right?",
            ),
        ],
    )
    tr_path.write_text(tr.model_dump_json(), encoding="utf-8")
    src = tmp_path / "pod.mp4"
    src.write_bytes(b"fake-video-bytes")
    return ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(src),
            local_path=src,
            title="Podcast Seru Episode 12",
            channel_name="Raditya Dika",
            video_id="pod12",
            duration_seconds=120.0,
            heatmap=[HeatmapPoint(start_time=12.0, end_time=28.0, value=0.92)],
            excitement_peaks=[ExcitementPeak(start_time=14.0, end_time=18.0, score=0.88)],
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="Plot Twist Podcast",
                hook_line="Tunggu dulu!",
                start_seconds=10.0,
                end_seconds=32.0,
                reason="Reaksi kaget dan puncak heatmap.",
                hook_score=9,
                retention_score=9,
                completeness_score=9,
                selected=True,
            ),
            ClipCandidate(
                title="Bagian Kedua",
                start_seconds=45.0,
                end_seconds=65.0,
                reason="Diskusi seru.",
                hook_score=7,
                retention_score=7,
                completeness_score=7,
                selected=True,
            ),
        ],
    )


def test_subtitles_extract_resync_and_srt(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    tr = Transcript.model_validate_json(manifest.transcript_path.read_text(encoding="utf-8"))
    segs = subtitles.extract_clip_segments(tr, 10.0, 32.0)
    assert len(segs) == 2

    # Unchanged text/time preserves exact word timestamps
    same = subtitles.resync_segment_words(segs[0], segs[0].text)
    assert same.words == segs[0].words

    # Editing text redistributes word timings proportionally across segment span
    edited = subtitles.resync_segment_words(segs[0], "IShowSpeed plot twist!")
    assert len(edited.words) == 3
    assert edited.words[0].word == "IShowSpeed"
    assert edited.words[0].start == segs[0].start
    assert edited.words[-1].end == segs[0].end

    # Table row round-trip back to absolute timestamps
    rows = subtitles.segments_to_editor_rows(segs, clip_start=10.0)
    rows[0]["text"] = "Raditya Dika plot twist!"
    rows[0]["translation"] = "Raditya Dika shocked everyone!"
    updated = subtitles.apply_edited_rows_to_segments(segs, rows, clip_start=10.0)
    assert updated[0].text == "Raditya Dika plot twist!"
    assert updated[0].start == 10.0
    assert updated[0].translation_en == "Raditya Dika shocked everyone!"

    # SRT formatting (original, translated, bilingual)
    srt_orig = subtitles.segments_to_srt(updated, clip_start=10.0, translation_mode="none")
    assert "00:00:00,000 --> 00:00:10,000" in srt_orig
    assert "Raditya Dika plot twist!" in srt_orig

    srt_tr = subtitles.segments_to_srt(updated, clip_start=10.0, translation_mode="translate_en")
    assert "Raditya Dika shocked everyone!" in srt_tr

    srt_bi = subtitles.segments_to_srt(updated, clip_start=10.0, translation_mode="bilingual_en")
    assert "Raditya Dika plot twist!\nRaditya Dika shocked everyone!" in srt_bi


def test_nle_export_fcpxml_premiere_and_zip(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    out_dir = tmp_path / "nle"
    files = nle_export.export_nle_package(manifest, out_dir, translation_mode="none")

    fcpxml_path = files["fcpxml"]
    premiere_path = files["premiere_xml"]
    combined_srt = files["combined_srt"]
    assert isinstance(fcpxml_path, Path) and fcpxml_path.is_file()
    assert isinstance(premiere_path, Path) and premiere_path.is_file()
    assert isinstance(combined_srt, Path) and combined_srt.is_file()

    fcp_root = ET.fromstring(fcpxml_path.read_text(encoding="utf-8"))
    assert fcp_root.tag == "fcpxml"
    assert fcp_root.attrib["version"] == "1.10"
    assert len(fcp_root.findall(".//asset-clip")) == 2
    assert len(fcp_root.findall(".//marker")) == 2

    pr_root = ET.fromstring(premiere_path.read_text(encoding="utf-8"))
    assert pr_root.tag == "xmeml"
    assert len(pr_root.findall(".//video/track/clipitem")) == 2
    assert len(pr_root.findall(".//audio/track")) == 2
    assert len(pr_root.findall(".//marker")) == 2

    zip_bytes = nle_export.build_nle_zip_bytes(manifest, tmp_path / "tmp_nle")
    with zipfile.ZipFile(nle_export.io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
    assert any(n.endswith(".fcpxml") for n in names)
    assert any(n.endswith("_Premiere.xml") for n in names)
    assert any(n.endswith(".srt") and not n.startswith("clips_srt/") for n in names)
    assert any(n.startswith("clips_srt/") and n.endswith(".srt") for n in names)


def test_face_track_auto_ai_decisions() -> None:
    # 0 faces -> blur_fill
    d_blur = decide_framing_from_frame_faces([[], [], [], []], [0.0, 1.0, 2.0, 3.0])
    assert d_blur.mode == "blur_fill"

    # 1 dominant face -> single_face
    d_single = decide_framing_from_frame_faces(
        [
            [FaceDetection(cx=0.35, cy=0.4, w=0.18, h=0.25)],
            [FaceDetection(cx=0.40, cy=0.4, w=0.18, h=0.25)],
            [FaceDetection(cx=0.60, cy=0.4, w=0.18, h=0.25)],
            [FaceDetection(cx=0.62, cy=0.4, w=0.18, h=0.25)],
        ],
        [0.0, 1.0, 2.0, 3.0],
    )
    assert d_single.mode == "single_face"
    assert d_single.crop_x_expr is not None

    # 2 well-separated speakers -> dual_split
    two_faces = [
        FaceDetection(cx=0.25, cy=0.4, w=0.16, h=0.22),
        FaceDetection(cx=0.75, cy=0.4, w=0.16, h=0.22),
    ]
    d_dual = decide_framing_from_frame_faces(
        [two_faces, two_faces, two_faces, []],
        [0.0, 1.0, 2.0, 3.0],
    )
    assert d_dual.mode == "dual_split"
    assert d_dual.top_crop_expr is not None and d_dual.bottom_crop_expr is not None


def test_styling_10_presets_red_gradient_source_badge_and_layouts(tmp_path: Path) -> None:
    expected_styles = {
        "hormozi",
        "youtube_yellow",
        "mrbeast",
        "box_red",
        "box_yellow",
        "neon",
        "clean",
        "minimal_white",
        "editorial_warm",
        "arcade_retro",
    }
    assert expected_styles.issubset(set(styling.CAPTION_THEMES.keys()))
    assert styling.CAPTION_THEMES["box_red"].border_style == 3

    red_png, rw, rh = styling.render_pill_hook_banner_png(
        text="Poster Doomsday Jelek? Ini Buktinya!",
        style="red_gradient",
        output_path=tmp_path / "red_banner.png",
        play_res_x=1080,
        play_res_y=1920,
    )
    assert red_png.is_file() and rw > 100 and rh > 50

    sb_png, sw, sh = styling.render_source_badge_png(
        "Raditya Dika",
        tmp_path / "source_badge.png",
        play_res_x=1080,
        play_res_y=1920,
    )
    assert sb_png.is_file() and sw > 80 and sh > 24

    assert styling._layout_dimensions("portrait_crop") == (1080, 1350)
    assert styling._layout_dimensions("portrait_blur") == (1080, 1350)

    fc_dual, _vf, _lbl = styling.build_layout_filter("vertical_dual_split")
    assert fc_dual is not None and "vstack=inputs=2" in fc_dual and "1080:960" in fc_dual

    cand = ClipCandidate(
        title="Demo", start_seconds=0.0, end_seconds=10.0, reason="r", hook_score=8
    )
    plan = styling.build_render_plan(
        candidate=cand,
        options=RenderOptions(
            layout="portrait_crop",
            hook_banner_style="red_gradient",
            show_opening_hook=True,
            show_source_badge=True,
            caption_style="youtube_yellow",
        ),
        transcript=None,
        temp_dir=tmp_path,
        clip_index=1,
        source_channel_name="Raditya Dika",
    )
    assert plan.source_badge_path is not None and plan.source_badge_path.is_file()
    assert plan.hook_banner_path is not None and plan.hook_banner_path.is_file()
    assert plan.filter_complex is not None and "overlay=36:H-h-42" in plan.filter_complex


def test_analyze_focus_prompt_and_local_heuristic(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    tr = Transcript.model_validate_json(manifest.transcript_path.read_text(encoding="utf-8"))
    prompt = analyze.build_analysis_prompt(
        tr,
        video_source=manifest.source,
        focus_prompt="momen plot twist kaget",
    )
    assert "USER PRIORITY FOCUS" in prompt
    assert "momen plot twist kaget" in prompt

    local_clips = analyze.select_clips_local_heuristic(
        tr,
        video_source=manifest.source,
        moment_mix="action",
        min_duration_seconds=10,
        max_duration_seconds=30,
        max_clips=3,
        focus_prompt="plot twist",
    )
    assert len(local_clips) >= 1
    assert local_clips[0].start_seconds == 10.0
    assert "Raditya Dika" in local_clips[0].title


def test_profiles_crud_and_json_roundtrip(tmp_path: Path) -> None:
    prof_dir = tmp_path / "profiles"
    opts = RenderOptions(
        layout="portrait_crop",
        caption_style="box_red",
        hook_banner_style="red_gradient",
        show_source_badge=True,
        source_badge_text="TEST CREATOR",
        subtitle_target_language="ja",
    )
    saved_path = profiles.save_profile("IG Feed Red", opts, prof_dir)
    assert saved_path.is_file()

    listing = profiles.list_profiles(prof_dir)
    assert len(listing) == 1 and listing[0][0] == "IG Feed Red"

    loaded = profiles.load_profile(saved_path)
    assert loaded.options.caption_style == "box_red"
    assert loaded.options.subtitle_target_language == "ja"

    exported = profiles.export_profile_json(loaded)
    imp_prof, imp_path = profiles.import_profile_json(exported, tmp_path / "profiles_imp")
    assert imp_prof.name == "IG Feed Red"
    assert imp_path.is_file()
    assert profiles.delete_profile(saved_path) is True
    assert profiles.list_profiles(prof_dir) == []


def test_translate_8_languages_and_groq_whisper_mock(tmp_path: Path, monkeypatch) -> None:
    segs = [TranscriptSegment(start=0.0, end=3.0, text="This moment is completely crazy!")]
    tr = Transcript(language="en", segments=segs)
    cfg = replace(Settings.load(env_file=Path("nonexistent.env")), groq_api_key="gsk_test_123")
    seen_prompts: list[str] = []

    def _fake_json(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        return (json.dumps({"translations": [{"index": 1, "en": "この瞬間は本当にすごい！"}]}), "m")

    monkeypatch.setattr(translate, "generate_structured_json", _fake_json)
    out_tr = translate.translate_clip_transcript(
        tr, cfg, target_language="ja", client=object()
    )
    assert "Japanese" in seen_prompts[0]
    assert out_tr.segments[0].translation_en == "この瞬間は本当にすごい！"

    # Mock Groq Whisper HTTP response
    fake_media = tmp_path / "audio.mp4"
    fake_media.write_bytes(b"media")

    def _fake_run(cmd, **kwargs):
        mp3_out = Path(cmd[-1])
        mp3_out.write_bytes(b"ID3fake")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    class _FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "language": "indonesian",
                "words": [
                    {"start": 0.1, "end": 0.5, "word": "Halo"},
                    {"start": 0.6, "end": 1.1, "word": "dunia"},
                ],
                "segments": [{"start": 0.1, "end": 1.1, "text": "Halo dunia"}],
            }

    import requests

    monkeypatch.setattr(transcribe.subprocess, "run", _fake_run)
    monkeypatch.setattr(requests, "post", lambda *a, **kw: _FakeResp())
    groq_tr = transcribe.transcribe_with_groq_whisper(
        fake_media,
        cfg,
        start_seconds=0.0,
        end_seconds=2.0,
        time_offset_seconds=5.0,
        ffmpeg_bin="ffmpeg",
    )
    assert groq_tr.language == "indonesian"
    assert len(groq_tr.segments) == 1
    assert groq_tr.segments[0].start == 5.1
    assert groq_tr.segments[0].words[0].word == "Halo"


def test_diagnostics_secret_free_and_subfolder_isolation(tmp_path: Path) -> None:
    cfg = replace(
        Settings.load(env_file=Path("nonexistent.env")),
        gemini_api_key="AIza_SUPER_SECRET_TEST",
        groq_api_key="gsk_SUPER_SECRET_TEST",
    )
    info = diagnostics.collect_hardware_diagnostics(cfg)
    report = diagnostics.format_diagnostics_report(info)
    assert "AIza_SUPER_SECRET_TEST" not in report
    assert "gsk_SUPER_SECRET_TEST" not in report
    assert "Auto Clipper Studio Diagnostics" in report

    import datetime as dt

    d1 = diagnostics.resolve_render_output_dir(
        tmp_path, "Podcast Seru", isolate_subfolders=True, today=dt.date(2026, 12, 25)
    )
    assert d1.name == "261225 - podcast seru"
    (d1 / "clip1.mp4").write_bytes(b"mp4")
    d2 = diagnostics.resolve_render_output_dir(
        tmp_path, "Podcast Seru", isolate_subfolders=True, today=dt.date(2026, 12, 25)
    )
    assert d2.name == "Render 2" and d2.parent == d1


def test_pipeline_subtitle_override_zero_token_and_srt_zip(tmp_path: Path, monkeypatch) -> None:
    manifest = _sample_manifest(tmp_path)
    override_segs = [
        TranscriptSegment(
            start=10.0,
            end=15.0,
            text="Koreksi manual akurat!",
            words=[
                WordTimestamp(start=10.0, end=11.5, word="Koreksi"),
                WordTimestamp(start=11.5, end=13.0, word="manual"),
                WordTimestamp(start=13.0, end=15.0, word="akurat!"),
            ],
        )
    ]
    manifest.candidates[0] = manifest.candidates[0].model_copy(
        update={"subtitle_override": override_segs}
    )
    base = Settings.load(env_file=Path("nonexistent.env"))
    cfg = replace(
        base,
        data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
    )
    cfg.ensure_directories()

    def _must_not_call(*args, **kwargs):
        raise AssertionError("AI/Whisper transcription must be bypassed when subtitle_override set")

    def _fake_cut(src, cand, out_path, cfg, **kwargs):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp4-content")
        return RenderedClip(
            candidate=cand,
            output_path=out_path,
            duration_seconds=cand.duration_seconds,
            candidate_index=kwargs.get("candidate_index"),
        )

    monkeypatch.setattr(pipeline, "transcribe_clip_with_gemini_audio", _must_not_call)
    monkeypatch.setattr(pipeline, "transcribe_clip_slice", _must_not_call)
    monkeypatch.setattr(pipeline, "ensure_ffmpeg_available", lambda c: "ffmpeg")
    monkeypatch.setattr(pipeline, "cut_single_clip", _fake_cut)

    res = pipeline.render_manifest(
        manifest,
        cfg,
        render_options=RenderOptions(
            layout="vertical_crop",
            caption_style="youtube_yellow",
            subtitle_source="gemini_audio",
            subtitle_translation="none",
        ),
        clip_indices=[0],
    )
    assert len(res.clips) == 1
    srt_path = res.clips[0].output_path.with_suffix(".srt")
    assert srt_path.is_file()
    assert "Koreksi manual akurat!" in srt_path.read_text(encoding="utf-8")

    zip_path = tmp_path / "out.zip"
    create_clips_zip(res.clips, zip_path, include_captions=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert srt_path.name in zf.namelist()
