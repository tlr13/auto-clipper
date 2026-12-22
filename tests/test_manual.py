"""Unit tests for manual timestamp parsing, manifest creation, and clip auto-titling."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from auto_clipper.audio_ai import ClipTitleMetadata, heuristic_title_from_transcript
from auto_clipper.config import Settings
from auto_clipper.manual import (
    append_manual_clips_to_manifest,
    auto_fill_clip_title_from_media,
    build_manual_candidate,
    create_manual_manifest,
    merge_transcript_segments,
    parse_manual_clip_lines,
    parse_timestamp_to_seconds,
)
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    ManualClipSpec,
    RenderedClip,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    VideoSource,
)
from auto_clipper.pipeline import render_manifest


def _make_settings(tmp_path: Path, *, gemini_api_key: str = "") -> Settings:
    return replace(
        Settings.load(),
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        inputs_dir=tmp_path / "data" / "inputs",
        transcripts_dir=tmp_path / "data" / "transcripts",
        manifests_dir=tmp_path / "data" / "manifests",
        outputs_dir=tmp_path / "data" / "outputs",
        temp_dir=tmp_path / "data" / "temp",
        assets_dir=tmp_path / "assets",
        uploads_dir=tmp_path / "data" / "uploads",
        cookies_path=tmp_path / "data" / "cookies.txt",
        gemini_api_key=gemini_api_key,
        llm_provider="gemini",
    )


def test_parse_timestamp_to_seconds_formats() -> None:
    assert parse_timestamp_to_seconds("01:23:10") == 4990.0
    assert parse_timestamp_to_seconds("1:05:02.5") == 3902.5
    assert parse_timestamp_to_seconds("15:30") == 930.0
    assert parse_timestamp_to_seconds("00:45.25") == 45.25
    assert parse_timestamp_to_seconds("95") == 95.0
    assert parse_timestamp_to_seconds("95,5") == 95.5
    assert parse_timestamp_to_seconds("1h23m10s") == 4990.0
    assert parse_timestamp_to_seconds("23m10s") == 1390.0
    assert parse_timestamp_to_seconds("45s") == 45.0


@pytest.mark.parametrize("bad", ["", "-5", "01:75", "1:60:00", "abc", "1:2:3:4"])
def test_parse_timestamp_to_seconds_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_timestamp_to_seconds(bad)


def test_parse_manual_clip_lines_multi_formats() -> None:
    raw = """
    # Catatan replay Twitch Windah
    01:23:10 - 01:23:55
    2. 02:45:00 - 02:45:42 | Jumpscare paling parah
    - 15:10 -> 15:50 | Plot twist ending | Wait what just happened?!
    1h02m10s sampai 1h02m55s ; Momen kocak banget
    300 - 345 Reaksi chat meledak
    """
    specs = parse_manual_clip_lines(raw)
    assert len(specs) == 5

    assert specs[0].start_seconds == 4990.0
    assert specs[0].end_seconds == 5035.0
    assert specs[0].title == ""

    assert specs[1].start_seconds == 9900.0
    assert specs[1].end_seconds == 9942.0
    assert specs[1].title == "Jumpscare paling parah"

    assert specs[2].title == "Plot twist ending"
    assert specs[2].hook_line == "Wait what just happened?!"

    assert specs[3].start_seconds == 3730.0
    assert specs[3].end_seconds == 3775.0
    assert specs[3].title == "Momen kocak banget"

    assert specs[4].start_seconds == 300.0
    assert specs[4].end_seconds == 345.0
    assert specs[4].title == "Reaksi chat meledak"


def test_parse_manual_clip_lines_rejects_inverted_range() -> None:
    with pytest.raises(ValueError, match="Baris 1"):
        parse_manual_clip_lines("05:00 - 04:30 | Terbalik")


def test_build_manual_candidate_auto_title_and_duration_clamp() -> None:
    spec_blank = ManualClipSpec(start_seconds=100.0, end_seconds=150.0, title="")
    cand = build_manual_candidate(
        spec_blank,
        index=1,
        auto_title_when_blank=True,
        duration_limit=140.0,
    )
    assert cand.is_manual is True
    assert cand.needs_auto_title is True
    assert cand.end_seconds == 140.0
    assert "Klip Manual #1" in cand.title

    spec_named = ManualClipSpec(start_seconds=10.0, end_seconds=40.0, title="Epic Clutch")
    cand2 = build_manual_candidate(spec_named, index=2, auto_title_when_blank=True)
    assert cand2.needs_auto_title is False
    assert cand2.title == "Epic Clutch"

    with pytest.raises(ValueError, match="melebihi durasi"):
        build_manual_candidate(
            ManualClipSpec(start_seconds=500.0, end_seconds=540.0),
            index=3,
            duration_limit=300.0,
        )


def test_heuristic_title_from_transcript_offline_safe_mode() -> None:
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(start=10.0, end=14.0, text="Wait he thought a tank rolled in here!"),
            TranscriptSegment(start=14.5, end=18.0, text="Bro that was insane"),
        ],
    )
    meta = heuristic_title_from_transcript(tr, 10.0, 20.0, safe_mode=True)
    assert "tank" not in meta.title.lower()
    assert "giant vehicle" in meta.title.lower()
    assert meta.hook_line


def test_merge_transcript_segments_preserves_non_overlapping(tmp_path: Path) -> None:
    tr_path = tmp_path / "vod_manual.json"
    first = Transcript(
        language="id",
        segments=[TranscriptSegment(start=10.0, end=15.0, text="Halo semua")],
    )
    merge_transcript_segments(tr_path, first)

    second = Transcript(
        language="id",
        segments=[TranscriptSegment(start=100.0, end=105.0, text="Kaget banget ini")],
    )
    merged = merge_transcript_segments(tr_path, second)
    assert len(merged.segments) == 2
    assert [s.text for s in merged.segments] == ["Halo semua", "Kaget banget ini"]


def test_create_manual_manifest_metadata_only_and_pre_auto_title(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, gemini_api_key="test-key-123")
    fake_source = VideoSource(
        source_type="youtube",
        original_input="https://www.twitch.tv/videos/123456789",
        local_path=cfg.inputs_dir / "123456789.remote",
        title="IRL Stream 4 Hours",
        video_id="123456789",
        duration_seconds=14400.0,
        is_audio_only=True,
        transcript_source="manual",
    )
    temp_slice = cfg.temp_dir / "123456789_autotitle_01.m4a"

    def _fake_audio_dl(*args, **kwargs):
        temp_slice.parent.mkdir(parents=True, exist_ok=True)
        temp_slice.write_bytes(b"fake-audio")
        return temp_slice, 4988.0

    def _fake_gemini_meta(*args, **kwargs):
        return (
            ClipTitleMetadata(
                title="Reaksi Kaget Ketemu Robot",
                hook_line="Wait, is that actually real?!",
                reason="Streamer kaget melihat robot berjalan di depan kamera.",
            ),
            Transcript(
                language="en",
                segments=[
                    TranscriptSegment(start=4990.0, end=4994.0, text="Wait is that actually real?")
                ],
            ),
        )

    specs = [
        ManualClipSpec(start_seconds=4990.0, end_seconds=5035.0, title=""),
        ManualClipSpec(start_seconds=9000.0, end_seconds=9040.0, title="Judul Sendiri"),
    ]

    with (
        patch("auto_clipper.manual.fetch_video_metadata", return_value=fake_source),
        patch("auto_clipper.manual.download_audio_section", side_effect=_fake_audio_dl) as dl_mock,
        patch(
            "auto_clipper.manual.generate_clip_metadata_from_audio",
            side_effect=_fake_gemini_meta,
        ),
    ):
        manifest, manifest_path = create_manual_manifest(
            "https://www.twitch.tv/videos/123456789",
            "youtube",
            specs,
            cfg,
            auto_title_when_blank=True,
            auto_title_now=True,
        )

    assert manifest_path.is_file()
    assert manifest_path.name == "123456789_manual.manifest.json"
    # Only blank-titled clip triggered audio section download (clip #2 already had a title)
    assert dl_mock.call_count == 1
    assert not temp_slice.exists()  # temp slice cleaned up

    assert manifest.candidates[0].title == "Reaksi Kaget Ketemu Robot"
    assert manifest.candidates[0].hook_line == "Wait, is that actually real?!"
    assert manifest.candidates[0].needs_auto_title is False
    assert manifest.candidates[1].title == "Judul Sendiri"
    assert manifest.transcript_path.is_file()


def test_create_manual_manifest_deferred_auto_title_downloads_nothing(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, gemini_api_key="test-key-123")
    fake_source = VideoSource(
        source_type="youtube",
        original_input="https://www.youtube.com/watch?v=abc12345678",
        local_path=cfg.inputs_dir / "abc12345678.remote",
        title="Long Replay",
        video_id="abc12345678",
        duration_seconds=7200.0,
        is_audio_only=True,
        transcript_source="manual",
    )
    specs = [ManualClipSpec(start_seconds=600.0, end_seconds=645.0, title="")]

    with (
        patch("auto_clipper.manual.fetch_video_metadata", return_value=fake_source),
        patch("auto_clipper.manual.download_audio_section") as dl_mock,
    ):
        manifest, _ = create_manual_manifest(
            "https://www.youtube.com/watch?v=abc12345678",
            "youtube",
            specs,
            cfg,
            auto_title_when_blank=True,
            auto_title_now=False,
        )

    dl_mock.assert_not_called()
    assert manifest.candidates[0].needs_auto_title is True
    assert manifest.candidates[0].is_manual is True


def test_append_manual_clips_to_existing_manifest(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.ensure_directories()
    tr_path = cfg.transcripts_dir / "vid1.json"
    manifest_path = cfg.manifests_dir / "vid1.manifest.json"
    existing = ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input="vid1.mp4",
            local_path=tmp_path / "vid1.mp4",
            title="Video 1",
            video_id="vid1",
            duration_seconds=600.0,
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="AI Pick #1",
                start_seconds=10.0,
                end_seconds=45.0,
                reason="AI highlight",
                hook_score=8,
            )
        ],
    )

    updated = append_manual_clips_to_manifest(
        existing,
        [ManualClipSpec(start_seconds=120.0, end_seconds=165.0, title="Manual Bonus")],
        cfg,
        manifest_path=manifest_path,
        auto_title_now=False,
    )
    assert len(updated.candidates) == 2
    assert updated.candidates[0].title == "AI Pick #1"
    assert updated.candidates[1].title == "Manual Bonus"
    assert updated.candidates[1].is_manual is True
    assert manifest_path.is_file()


def test_auto_fill_clip_title_uses_existing_transcript_without_audio(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, gemini_api_key="test-key-123")
    tr = Transcript(
        language="id",
        segments=[
            TranscriptSegment(start=100.0, end=110.0, text="Eh kok pintunya kebuka sendiri guys!")
        ],
    )
    cand = ClipCandidate(
        title="Klip Manual #1 (01:40 - 02:10)",
        start_seconds=100.0,
        end_seconds=130.0,
        reason="Manual",
        hook_score=9,
        is_manual=True,
        needs_auto_title=True,
    )

    with patch(
        "auto_clipper.manual.generate_clip_metadata_from_transcript",
        return_value=ClipTitleMetadata(
            title="Pintu Kebuka Sendiri Bikin Panik",
            hook_line="Eh kok pintunya kebuka sendiri guys!",
            reason="Momen horor saat pintu terbuka sendiri.",
        ),
    ) as tr_llm:
        updated, new_tr = auto_fill_clip_title_from_media(
            cand,
            None,
            0.0,
            30.0,
            cfg,
            existing_transcript=tr,
        )

    tr_llm.assert_called_once()
    assert new_tr is None
    assert updated.title == "Pintu Kebuka Sendiri Bikin Panik"
    assert updated.needs_auto_title is False


def test_render_manifest_auto_titles_deferred_manual_clip_before_cutting(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, gemini_api_key="test-key-123")
    cfg.ensure_directories()
    fake_video = cfg.inputs_dir / "vod99.mp4"
    fake_video.write_bytes(b"fake-mp4")
    manifest_path = cfg.manifests_dir / "vod99_manual.manifest.json"
    manifest = ClipManifest(
        source=VideoSource(
            source_type="local",
            original_input=str(fake_video),
            local_path=fake_video,
            title="Stream Replay",
            video_id="vod99",
            duration_seconds=300.0,
            is_audio_only=False,
            transcript_source="manual",
        ),
        transcript_path=cfg.transcripts_dir / "vod99_manual.json",
        candidates=[
            ClipCandidate(
                title="Klip Manual #1 (01:00 - 01:30)",
                start_seconds=60.0,
                end_seconds=90.0,
                reason="Auto",
                hook_score=9,
                is_manual=True,
                needs_auto_title=True,
            )
        ],
    )

    captured_output_paths: list[Path] = []

    def _fake_cut_single(src, candidate, output_path, settings, **kwargs):
        captured_output_paths.append(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"rendered")
        return RenderedClip(
            candidate=candidate,
            output_path=output_path,
            duration_seconds=candidate.duration_seconds,
            candidate_index=kwargs.get("candidate_index"),
        )

    fake_encoder = SimpleNamespace(
        name="libx264",
        is_hardware=False,
        ffmpeg_args=["-c:v", "libx264"],
    )
    filled = manifest.candidates[0].model_copy(
        update={
            "title": "Clutch Gila Detik Terakhir",
            "hook_line": "NO WAY HE HIT THAT!",
            "needs_auto_title": False,
        }
    )

    with (
        patch("auto_clipper.pipeline.ensure_ffmpeg_available", return_value="ffmpeg"),
        patch("auto_clipper.pipeline.resolve_video_encoder", return_value=fake_encoder),
        patch(
            "auto_clipper.pipeline.auto_fill_clip_title_from_media",
            return_value=(filled, None),
        ),
        patch("auto_clipper.pipeline.cut_single_clip", side_effect=_fake_cut_single),
    ):
        result = render_manifest(
            manifest,
            cfg,
            manifest_path=manifest_path,
            render_options=RenderOptions(layout="original", caption_style="none"),
        )

    assert len(result.clips) == 1
    assert result.clips[0].candidate.title == "Clutch Gila Detik Terakhir"
    assert "clutch_gila_detik_terakhir" in captured_output_paths[0].name
    assert result.manifest is not None
    assert result.manifest.candidates[0].needs_auto_title is False
    # Persisted manifest on disk also reflects the new title
    reloaded = ClipManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert reloaded.candidates[0].title == "Clutch Gila Detik Terakhir"


def test_auto_fill_clip_title_forwards_creator_name(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, gemini_api_key="test-key-123")
    tr = Transcript(
        language="id",
        segments=[TranscriptSegment(start=10.0, end=20.0, text="Kita coba bintang enam!")],
    )
    cand = ClipCandidate(
        title="Klip Manual #1 (00:10 - 00:30)",
        start_seconds=10.0,
        end_seconds=30.0,
        reason="Manual",
        hook_score=9,
        is_manual=True,
        needs_auto_title=True,
    )

    with patch(
        "auto_clipper.manual.generate_clip_metadata_from_transcript",
        return_value=ClipTitleMetadata(
            title="Windah Nekat Uji Bintang Enam",
            hook_line="Kita coba bintang enam!",
            reason="Windah mencoba level buronan maksimal.",
        ),
    ) as tr_llm:
        updated, _ = auto_fill_clip_title_from_media(
            cand,
            None,
            0.0,
            20.0,
            cfg,
            source_title="GTA 6 Gameplay",
            creator_name="Windah Basudara",
            existing_transcript=tr,
        )

    assert tr_llm.call_args.kwargs["creator_name"] == "Windah Basudara"
    assert updated.title == "Windah Nekat Uji Bintang Enam"
