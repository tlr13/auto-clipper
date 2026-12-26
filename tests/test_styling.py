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
    assert "Style: HookBanner,Anton,74," in script
    # Default hook_text_source="title" renders bold uppercase short title instead of long dialogue
    assert "HookBanner,,0,0,0,,MOMEN PECAH" in script
    assert r"\\N" not in script
    assert "Style: Karaoke" in script
    assert "GILA" in script
    assert r"\c&H0000FFFF" in script
    # Safe-zone margins for Reels/TikTok/Shorts (110px horizontal, >= 31% bottom MarginV = 595px)
    assert ",110,110,595,1" in script

    # Explicit hook_text_source="hook_line" still renders spoken hook_line cleanly
    quote_opts = options.model_copy(update={"hook_text_source": "hook_line"})
    quote_script = build_ass_script(candidate=candidate, options=quote_opts, transcript=transcript)
    assert quote_script is not None
    assert r"Tunggu reaksi detik\Nke-3!" in quote_script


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


def test_hook_banner_keeps_third_line_and_strips_stage_tags() -> None:
    transcript = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                text="[In Mandarin] >> Wait robot?",
                words=[
                    WordTimestamp(start=0.1, end=0.3, word="[In"),
                    WordTimestamp(start=0.3, end=0.5, word="Mandarin]"),
                    WordTimestamp(start=0.6, end=0.7, word=">>"),
                    WordTimestamp(start=0.8, end=1.2, word="Wait"),
                    WordTimestamp(start=1.3, end=6.5, word="robot?"),
                ],
            )
        ],
    )
    cand = ClipCandidate(
        title="Robot",
        hook_line="Wait, chat, is she for real? Is this just a robot?",
        start_seconds=0.0,
        end_seconds=10.0,
        reason="Test",
        hook_score=9,
    )
    opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        show_opening_hook=True,
        hook_text_source="hook_line",
    )
    words = extract_clip_words(transcript, 0.0, 10.0)
    assert [w.word for w in words] == ["Wait", "robot?"]

    script = build_ass_script(candidate=cand, options=opts, transcript=transcript)
    assert script is not None
    assert "robot?" in script
    assert "MANDARIN" not in script
    # Last word capped <= 1.5s even though input word end was 6.5s (1.3 + 1.5 = 2.80)
    assert "0:00:02.80" in script


def test_hook_title_mode_caps_to_two_bold_lines_and_bilingual_uses_higher_safe_zone() -> None:
    cand = ClipCandidate(
        title="Unbelievable Same Day Delivery Speed Test In Hangzhou China Live Stream",
        hook_line="Like I said I bought them yesterday afternoon and they arrived today.",
        start_seconds=0.0,
        end_seconds=12.0,
        reason="Viral logistics shock",
        hook_score=9,
    )
    opts = RenderOptions(
        layout="vertical_crop",
        caption_style="hormozi",
        subtitle_translation="bilingual_en",
        show_opening_hook=True,
    )
    script = build_ass_script(candidate=cand, options=opts, transcript=None)
    assert script is not None
    hook_lines = [line for line in script.splitlines() if "HookBanner,,0,0,0,," in line]
    assert len(hook_lines) == 1
    hook_payload = hook_lines[0].split("HookBanner,,0,0,0,,", 1)[1]
    # Capped to at most 2 visual lines (at most one `\N` separator) and never uses raw hook_line
    assert hook_payload.count(r"\N") <= 1
    assert "LIKE I SAID" not in hook_payload
    assert "UNBELIEVABLE" in hook_payload
    # Bilingual mode lifts Karaoke to 34% from bottom (652px on 1920h) so TranslationEn stays safe
    assert ",110,110,652,1" in script
    assert "Style: TranslationEn,Montserrat,52," in script


def test_long_words_and_phrases_never_overflow_ass_frame() -> None:
    tr = Transcript(
        language="en",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                text="Parallax-corrected cubemaps, planar Super-Mega-Hyper-Ultra-Long-Word",
                words=[
                    WordTimestamp(start=0.0, end=0.9, word="Parallax-corrected"),
                    WordTimestamp(start=1.0, end=1.8, word="cubemaps,"),
                    WordTimestamp(start=1.9, end=2.5, word="planar"),
                    WordTimestamp(start=2.6, end=3.4, word="Super-Mega-Hyper-Ultra-Long-Word"),
                ],
            )
        ],
    )
    cand = ClipCandidate(
        title="SUPERMEGAHYPERULTRALONGTITLEWORD",
        start_seconds=0.0,
        end_seconds=4.0,
        reason="Overflow test",
        hook_score=9,
    )
    opts = RenderOptions(
        layout="vertical_split",
        caption_style="hormozi",
        caption_font="Montserrat",
        show_opening_hook=True,
        title_font="Montserrat",
        words_per_caption=3,
    )
    script = build_ass_script(candidate=cand, options=opts, transcript=tr)
    assert script is not None
    # ASS smart auto-wrap enabled (WrapStyle: 0 instead of disabled WrapStyle: 2)
    assert "WrapStyle: 0" in script
    assert "WrapStyle: 2" not in script

    karaoke_lines = [line for line in script.splitlines() if ",Karaoke,," in line]
    # "PARALLAX-CORRECTED" is broken into its own chunk (not packed with "CUBEMAPS, PLANAR")
    assert any("PARALLAX-CORRECTED" in line and "CUBEMAPS" not in line for line in karaoke_lines)
    # "CUBEMAPS," and "PLANAR" fit cleanly together in the next chunk
    assert any("CUBEMAPS," in line and "PLANAR" in line for line in karaoke_lines)
    # Extreme 32-char single word gets inline `{\fs<smaller>}` auto-fit so it stays inside frame
    mega_lines = [line for line in karaoke_lines if "SUPER-MEGA-HYPER-ULTRA-LONG-WORD" in line]
    assert mega_lines
    assert r"{\fs" in mega_lines[0]

    # HookBanner with extreme unbroken title word automatically shrinks below default 74px
    # and stays below the 720px facecam seam in vertical_split
    hook_style = [line for line in script.splitlines() if line.startswith("Style: HookBanner,")][0]
    hook_parts = hook_style.split(",")
    hook_fs = int(hook_parts[2])
    hook_margin_v = int(hook_parts[21])
    assert 28 <= hook_fs < 74
    assert hook_margin_v >= 720


def test_white_pill_hook_banner_png_and_overlay_filter_plan(tmp_path: Path) -> None:
    from PIL import Image

    from auto_clipper.styling import build_render_plan

    cand = ClipCandidate(
        title="xQc spent $2,604 making a Roblox game with AI",
        start_seconds=0.0,
        end_seconds=12.0,
        reason="Viral clip",
        hook_score=9,
    )
    opts = RenderOptions(
        layout="vertical_split",
        caption_style="none",
        show_opening_hook=True,
        hook_banner_style="white_pill",
        hook_duration_mode="timed",
        opening_hook_seconds=4.5,
        title_font="Inter",
    )

    # Pill styles must NOT emit duplicate ASS HookBanner
    assert build_ass_script(candidate=cand, options=opts, transcript=None) is None

    plan = build_render_plan(
        candidate=cand,
        options=opts,
        transcript=None,
        temp_dir=tmp_path,
        clip_index=1,
        audio_loudnorm=False,
    )
    assert plan.hook_banner_path is not None and plan.hook_banner_path.is_file()
    assert len(plan.extra_inputs) == 1
    assert plan.extra_inputs[0][1] == plan.hook_banner_path
    assert plan.filter_complex is not None
    assert "overlay=(W-w)/2:736:" in plan.filter_complex
    assert "eof_action=repeat:enable='between(t,0,4.500)'" in plan.filter_complex

    with Image.open(plan.hook_banner_path) as im:
        assert im.mode == "RGBA"
        w, h = im.size
        assert 200 <= w <= 1040
        assert 80 <= h <= 420
        # Outer corner transparent, center interior solid bright white or black text
        assert im.getpixel((0, 0))[3] == 0

    # Entire duration mode omits `enable='between(...)'` so pill stays for whole clip
    entire_opts = opts.model_copy(
        update={"hook_banner_style": "yellow_pill", "hook_duration_mode": "entire"}
    )
    entire_plan = build_render_plan(
        candidate=cand,
        options=entire_opts,
        transcript=None,
        temp_dir=tmp_path,
        clip_index=2,
        audio_loudnorm=False,
    )
    assert entire_plan.filter_complex is not None
    assert "enable='between" not in entire_plan.filter_complex
    assert entire_plan.hook_banner_path is not None and entire_plan.hook_banner_path.is_file()
