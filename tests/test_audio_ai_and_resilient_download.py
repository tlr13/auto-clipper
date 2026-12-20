"""Tests for Gemini Multimodal Audio subtitles, CJK font switch, & resilient partial downloads."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper.audio_ai import transcribe_clip_with_gemini_audio
from auto_clipper.config import Settings
from auto_clipper.encoders import CPU_X264
from auto_clipper.ingest import _make_ytdlp_progress_hook, download_video_section
from auto_clipper.models import (
    ClipCandidate,
    ClipManifest,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    VideoSource,
)
from auto_clipper.pipeline import render_manifest
from auto_clipper.styling import build_ass_script


def test_gemini_audio_multimodal_transcribes_code_switching_and_cjk_ass(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"video")

    monkeypatch.setattr(
        "auto_clipper.audio_ai.extract_clip_mp3_bytes",
        lambda *_a, **_kw: b"ID3" + b"\x00" * 1024,
    )

    captured: list[dict] = []
    fake_json = json.dumps(
        {
            "language": "zh, en",
            "segments": [
                {
                    "start": 1.0,
                    "end": 3.2,
                    "text": "你可以听到我吗？",
                    "translation_en": "Can you hear me?",
                },
                {
                    "start": 4.0,
                    "end": 6.0,
                    "text": "Wait chat, she's looking at me.",
                    "translation_en": "",
                },
            ],
        }
    )

    class FakeInteractions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(output_text=fake_json)

    settings = Settings.load(env_file=Path("nonexistent.env"))
    tr = transcribe_clip_with_gemini_audio(
        fake_video,
        0.0,
        10.0,
        settings,
        time_offset_seconds=100.0,
        include_english_translation=True,
        ffmpeg_bin="ffmpeg",
        client=SimpleNamespace(interactions=FakeInteractions()),
    )

    assert len(captured) == 1
    parts = captured[0]["input"]
    assert isinstance(parts, list) and len(parts) == 2
    assert parts[0]["type"] == "text"
    assert parts[1]["type"] == "audio"
    assert parts[1]["mime_type"] == "audio/mp3"

    assert tr.language == "zh, en"
    assert len(tr.segments) == 2
    assert tr.segments[0].start == 101.0
    assert tr.segments[0].text == "你可以听到我吗？"
    assert tr.segments[0].translation_en == "Can you hear me?"
    assert tr.segments[1].translation_en == ""

    # CJK-safe font auto-switch in ASS keeps Chinese crisp while TranslationEn stays Montserrat
    cand = ClipCandidate(
        title="Hangzhou Robot",
        start_seconds=100.0,
        end_seconds=110.0,
        reason="Viral",
        hook_score=9,
    )
    opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        caption_font="Montserrat",
        subtitle_translation="bilingual_en",
    )
    ass = build_ass_script(candidate=cand, options=opts, transcript=tr)
    assert ass is not None
    assert "Style: Karaoke,Montserrat" not in ass
    assert "Style: TranslationEn,Montserrat" in ass
    assert "你可以听到我吗？" in ass
    assert "Can you hear me?" in ass


def test_download_video_section_retries_on_403_and_succeeds_on_strategy_2(
    monkeypatch,
    tmp_path: Path,
) -> None:
    attempts: list[dict] = []

    class FlakyYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            attempts.append(self.opts)
            if len(attempts) == 1:
                # Simulate YouTube HTTP 403 on first DASH strategy
                (tmp_path / "sec01.f399.mp4.part").write_bytes(b"partial")
                raise RuntimeError("ERROR: ffmpeg exited with code 3436169992 (HTTP 403)")
            out = tmp_path / "sec01.mp4"
            out.write_bytes(b"valid-section-mp4")
            return {"id": "demo", "ext": "mp4"}

        def prepare_filename(self, _info):
            return str(tmp_path / "sec01.mp4")

    fake_utils = types.SimpleNamespace(download_range_func=lambda *_a: "ranges")
    fake_ydlp = types.SimpleNamespace(YoutubeDL=FlakyYDL)
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_ydlp)
    monkeypatch.setitem(sys.modules, "yt_dlp.utils", fake_utils)

    path, offset = download_video_section(
        "https://youtube.com/watch?v=demo",
        100.0,
        140.0,
        tmp_path,
        section_stem="sec01",
    )
    assert path == tmp_path / "sec01.mp4"
    assert offset == 96.0
    assert len(attempts) == 2
    assert attempts[0]["force_keyframes_at_cuts"] is True
    assert attempts[1]["force_keyframes_at_cuts"] is False
    # Leftover .part file from failed strategy 1 was cleaned up
    assert not (tmp_path / "sec01.f399.mp4.part").exists()


def test_pipeline_blocks_silent_full_download_for_long_vods(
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

    audio_file = settings.inputs_dir / "vod5h_audio.m4a"
    audio_file.write_bytes(b"audio")
    tr_path = settings.transcripts_dir / "vod5h.json"
    tr_path.write_text(
        Transcript(
            language="en",
            segments=[TranscriptSegment(start=10.0, end=30.0, text="Hello")],
        ).model_dump_json(),
        encoding="utf-8",
    )

    manifest = ClipManifest(
        source=VideoSource(
            source_type="youtube",
            original_input="https://youtube.com/watch?v=vod5h",
            local_path=audio_file,
            title="5 Hour Stream",
            video_id="vod5h",
            duration_seconds=18000.0,  # 5 hours!
            is_audio_only=True,
        ),
        transcript_path=tr_path,
        candidates=[
            ClipCandidate(
                title="Clip 1", start_seconds=10.0, end_seconds=30.0, reason="Test", hook_score=9
            )
        ],
    )

    monkeypatch.setattr("auto_clipper.pipeline.ensure_ffmpeg_available", lambda _s: "ffmpeg")
    monkeypatch.setattr(
        "auto_clipper.pipeline.resolve_video_encoder",
        lambda *_a, **_kw: CPU_X264,
    )
    monkeypatch.setattr(
        "auto_clipper.pipeline.download_video_section",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("HTTP 403 Forbidden")),
    )

    full_dl_called = [False]

    def fail_if_full_download(*_a, **_kw):
        full_dl_called[0] = True
        raise AssertionError("Should NEVER auto-download a 5-hour full VOD!")

    monkeypatch.setattr("auto_clipper.pipeline.ingest_youtube", fail_if_full_download)

    res = render_manifest(
        manifest,
        settings,
        render_options=RenderOptions(layout="vertical_crop", allow_full_video_fallback=False),
        continue_on_error=True,
    )
    assert full_dl_called[0] is False
    assert len(res.clips) == 0
    assert len(res.failed_clips) == 1
    assert "dibatalkan otomatis" in res.failed_clips[0].error


def test_ytdlp_progress_hook_emits_formatted_status() -> None:
    msgs: list[str] = []
    hook = _make_ytdlp_progress_hook(msgs.append, label="Potongan HD", min_interval_seconds=0.0)
    hook(
        {
            "status": "downloading",
            "downloaded_bytes": 10 * 1024 * 1024,
            "total_bytes": 20 * 1024 * 1024,
            "speed": 2 * 1024 * 1024,
            "eta": 5,
        }
    )
    assert len(msgs) == 1
    assert "50.0%" in msgs[0]
    assert "2.00 MB/s" in msgs[0]
    assert "ETA 00:05" in msgs[0]
