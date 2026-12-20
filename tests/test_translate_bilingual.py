"""Unit tests for automatic non-English -> English bilingual subtitle translation & ASS layout."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper.config import Settings
from auto_clipper.models import (
    ClipCandidate,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
)
from auto_clipper.styling import build_ass_script
from auto_clipper.translate import (
    needs_english_translation,
    translate_clip_transcript_to_english,
)


def test_needs_english_translation_detects_non_english_and_mixed_scripts() -> None:
    id_tr = Transcript(
        language="id",
        segments=[TranscriptSegment(start=0.0, end=3.0, text="Gila ini keren banget!")],
    )
    assert needs_english_translation(id_tr) is True

    pure_en_tr = Transcript(
        language="en",
        segments=[TranscriptSegment(start=0.0, end=3.0, text="Wait, is she a real robot?")],
    )
    assert needs_english_translation(pure_en_tr) is False

    mixed_cjk_tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(start=0.0, end=2.0, text="Yo chat!"),
            TranscriptSegment(start=2.5, end=5.0, text="这个机器人是真的吗"),
        ],
    )
    assert needs_english_translation(mixed_cjk_tr) is True


def test_translate_clip_transcript_via_llm_and_bilingual_ass() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    tr = Transcript(
        language="id",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=13.5,
                text="Gila ini parah banget bro!",
                words=[
                    WordTimestamp(start=10.0, end=10.6, word="Gila"),
                    WordTimestamp(start=10.7, end=11.1, word="ini"),
                    WordTimestamp(start=11.2, end=12.0, word="parah"),
                    WordTimestamp(start=12.1, end=12.8, word="banget"),
                    WordTimestamp(start=12.9, end=13.4, word="bro!"),
                ],
            ),
            TranscriptSegment(
                start=14.0,
                end=16.0,
                text="Wait, is that real?",
                words=[
                    WordTimestamp(start=14.0, end=14.4, word="Wait,"),
                    WordTimestamp(start=14.5, end=14.8, word="is"),
                    WordTimestamp(start=14.9, end=15.3, word="that"),
                    WordTimestamp(start=15.4, end=15.9, word="real?"),
                ],
            ),
        ],
    )

    llm_reply = json.dumps(
        {
            "translations": [
                {"index": 1, "en": "This is completely insane, bro!"},
                {"index": 2, "en": ""},  # Already English -> no duplicate line
            ]
        }
    )
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(output_text=llm_reply)
        )
    )

    translated = translate_clip_transcript_to_english(
        tr,
        settings,
        clip_start=10.0,
        clip_end=18.0,
        client=fake_client,
    )
    assert translated.segments[0].translation_en == "This is completely insane, bro!"
    assert translated.segments[1].translation_en == ""

    cand = ClipCandidate(
        title="Momen Gila",
        hook_line="Tunggu reaksi ini!",
        start_seconds=10.0,
        end_seconds=18.0,
        reason="Viral",
        hook_score=9,
    )

    # Bilingual mode emits BOTH Karaoke (original) and TranslationEn (English)
    bi_opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        caption_font="Montserrat",
        subtitle_translation="bilingual_en",
    )
    ass_bi = build_ass_script(candidate=cand, options=bi_opts, transcript=translated)
    assert ass_bi is not None
    assert "Style: TranslationEn" in ass_bi
    assert "GILA" in ass_bi
    assert "TranslationEn,,0,0,0,,This is completely insane, bro!" in ass_bi
    # Second segment was already English -> only 1 TranslationEn event emitted
    assert ass_bi.count("Dialogue: 1,") > 1
    assert ass_bi.count("TranslationEn,,") == 1

    # English-only mode replaces non-English karaoke with English translation
    en_opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        caption_font="Montserrat",
        subtitle_translation="translate_en",
    )
    ass_en = build_ass_script(candidate=cand, options=en_opts, transcript=translated)
    assert ass_en is not None
    assert "COMPLETELY" in ass_en
    assert "GILA" not in ass_en
    assert "TranslationEn,," not in ass_en


def test_translate_falls_back_to_local_whisper_when_llm_unavailable(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"video")

    base = Settings.load(env_file=Path("nonexistent.env"))
    no_key_settings = replace(base, llm_provider="gemini", gemini_api_key="")

    tr = Transcript(
        language="id",
        segments=[TranscriptSegment(start=10.0, end=14.0, text="Mantap jiwa sekali!")],
    )

    def fake_whisper_slice(*_a, task="transcribe", **_kw):
        assert task == "translate"
        return Transcript(
            language="id",
            segments=[TranscriptSegment(start=10.0, end=14.0, text="That is awesome!")],
        )

    monkeypatch.setattr("auto_clipper.transcribe.transcribe_clip_slice", fake_whisper_slice)
    result = translate_clip_transcript_to_english(
        tr,
        no_key_settings,
        clip_start=10.0,
        clip_end=15.0,
        media_path=fake_video,
        cut_start=0.0,
        cut_end=5.0,
        time_offset_seconds=10.0,
    )
    assert result.segments[0].translation_en == "That is awesome!"
