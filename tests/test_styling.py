"""Tests for vertical 9:16 layouts, opening hook banner, and karaoke ASS captions."""

from pathlib import Path

from auto_clipper.models import (
    ClipCandidate,
    RenderOptions,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
)
from auto_clipper.styling import (
    build_ass_script,
    build_layout_filter,
    escape_ffmpeg_filter_path,
    extract_clip_words,
    format_ass_time,
)


def test_format_ass_time_and_path_escaping(tmp_path: Path) -> None:
    assert format_ass_time(0.0) == "0:00:00.00"
    assert format_ass_time(65.25) == "0:01:05.25"

    sample = tmp_path / "test_sub.ass"
    escaped = escape_ffmpeg_filter_path(sample)
    assert "\\" not in escaped.replace(r"\:", "").replace(r"\'", "")


def test_build_ass_script_generates_hook_and_word_karaoke() -> None:
    transcript = Transcript(
        language="id",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=13.0,
                text="Gila ini parah banget",
                words=[
                    WordTimestamp(start=10.0, end=10.5, word="Gila"),
                    WordTimestamp(start=10.6, end=11.0, word="ini"),
                    WordTimestamp(start=11.1, end=11.8, word="parah"),
                    WordTimestamp(start=11.9, end=12.6, word="banget"),
                ],
            )
        ],
    )
    candidate = ClipCandidate(
        title="Momen Pecah",
        hook_line="Tunggu reaksi detik ke-3!",
        start_seconds=10.0,
        end_seconds=25.0,
        reason="Viral hype",
        hook_score=9,
    )
    options = RenderOptions(
        layout="vertical_blur",
        caption_style="hormozi",
        show_opening_hook=True,
        opening_hook_seconds=4.0,
        words_per_caption=3,
    )

    words = extract_clip_words(transcript, 10.0, 25.0)
    assert len(words) == 4
    assert words[0].start == 0.0

    script = build_ass_script(candidate=candidate, options=options, transcript=transcript)
    assert script is not None
    assert "Style: HookBanner" in script
    assert r"Tunggu reaksi detik\Nke-3!" in script
    assert r"\\N" not in script
    assert "Style: Karaoke" in script
    assert "GILA" in script
    assert r"\c&H0000FFFF" in script


def test_build_layout_filter_variants(tmp_path: Path) -> None:
    ass_file = tmp_path / "cap.ass"

    fc_crop, vf_crop, _ = build_layout_filter("vertical_crop", ass_path=ass_file)
    assert fc_crop is None
    assert vf_crop is not None
    assert "crop=1080:1920" in vf_crop
    assert "ass='" in vf_crop

    fc_blur, vf_blur, _ = build_layout_filter("vertical_blur", ass_path=ass_file)
    assert vf_blur is None
    assert fc_blur is not None
    assert "gblur=sigma=12" in fc_blur
    assert "boxblur" not in fc_blur

    fc_split, vf_split, _ = build_layout_filter(
        "vertical_split",
        facecam_position="mid_left",
        ass_path=ass_file,
    )
    assert vf_split is None
    assert fc_split is not None
    assert "vstack=inputs=2" in fc_split
    assert "crop=iw*0.24:ih*0.26:0:ih*0.41" in fc_split


def test_karaoke_groups_break_cleanly_at_sentence_punctuation() -> None:
    from auto_clipper.styling import _group_karaoke_words

    words = [
        WordTimestamp(start=0.0, end=0.3, word="Davis,"),
        WordTimestamp(start=0.3, end=0.6, word="you"),
        WordTimestamp(start=0.6, end=0.9, word="suck!"),
        WordTimestamp(start=1.0, end=1.3, word="No"),
        WordTimestamp(start=1.3, end=1.6, word="way!"),
    ]
    groups = _group_karaoke_words(words, max_words=3)
    assert [[w.word for w in g] for g in groups] == [
        ["Davis,", "you", "suck!"],
        ["No", "way!"],
    ]
