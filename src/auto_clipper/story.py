"""Narrated Breakdown / Multi-Clip Story scripting & FFmpeg multi-beat assembly engine.

Turns 2-5 short clips from a stream or podcast into ONE cohesive, meaningfully enhanced
storytelling Reel/Short/TikTok:
- Intro hook (visual climax preview + opening pill banner + host voiceover)
- For each beat: short non-overlapping bridge teaser + chapter pill + host narration
  followed by tight evidence clip with synced Karaoke subtitles
- Outro recap (closing question/CTA pill + host wrap-up)
- One seamless master pass with continuous BGM (with end fade-out), Hook SFX, top
  retention progress bar, top-left editorial badge, watermark, and -14 LUFS loudness.
"""

from __future__ import annotations

import subprocess
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.audio_ai import transcribe_clip_with_gemini_audio
from auto_clipper.config import Settings
from auto_clipper.cutter import ensure_ffmpeg_available, sanitize_filename
from auto_clipper.editorial import (
    _clean_spoken_script,
    _extract_transcript_excerpt,
    select_teaser_window,
    synthesize_commentary_audio,
)
from auto_clipper.encoders import resolve_video_encoder
from auto_clipper.face_track import detect_facecam_region, track_face_crop_expression
from auto_clipper.grade import resolve_video_pre_filter
from auto_clipper.ingest import _find_cached_video, download_video_section
from auto_clipper.llm import build_gemini_client, generate_structured_json
from auto_clipper.models import (
    CaptionLanguage,
    ClipCandidate,
    ClipManifest,
    RenderOptions,
    SocialCaptionPack,
    StoryBeat,
    StoryScript,
    StoryStyle,
    Transcript,
)
from auto_clipper.pacing import build_audio_edge_fade_clause
from auto_clipper.qc import apply_two_pass_loudnorm
from auto_clipper.social import (
    PLATFORM_SAFE_PROMPT_RULES,
    _normalize_hashtags,
    sanitize_social_caption_pack,
)
from auto_clipper.styling import (
    _build_ass_clause,
    _contains_cjk,
    _estimate_line_width_px,
    _fit_font_size_to_width,
    _layout_dimensions,
    _resolve_cjk_safe_font,
    _sanitize_ffmpeg_color,
    _watermark_overlay_coords,
    build_layout_filter,
    build_render_plan,
    escape_ass_text,
    format_ass_time,
    render_pill_hook_banner_png,
    render_source_badge_png,
)
from auto_clipper.transcribe import transcribe_clip_slice
from auto_clipper.translate import translate_clip_transcript

ProgressCallback = Callable[[str], None]
MAX_STORY_CLIPS = 5
MAX_AUTO_FULL_FALLBACK_SECONDS = 1200.0

STORY_STYLE_GUIDANCE: dict[StoryStyle, str] = {
    "breakdown": (
        "Story style: BREAKDOWN / ANALYSIS (chronological progression). Frame the arc clearly: "
        "setup -> escalation -> payoff, explaining why each moment connects or escalates."
    ),
    "top_moments": (
        "Story style: TOP MOMENTS COUNTDOWN (#N down to #1). Treat the LAST beat in the list as "
        "the #1 biggest climax and build rising anticipation across each chapter label."
    ),
    "recap": (
        "Story style: FAST STREAM RECAP. Keep narration snappy, witty, and brisk so viewers feel "
        "like they caught the best 60 seconds of a whole stream."
    ),
}

STORY_SYSTEM_INSTRUCTION = (
    "You are an elite short-form storytelling producer who transforms multiple raw stream or "
    "podcast moments into ONE genuinely original, cohesive Narrated Breakdown Reel/Short/TikTok. "
    "Your narration acts as an 'Invisible Host' threading every beat together with fresh context, "
    "stakes, humor, or insight—NEVER copying source dialogue verbatim. Keep every spoken line "
    "crisp and natural to read aloud, naturally include the streamer/creator name when known, "
    "strictly obey platform-safety moderation rules, and return strictly valid JSON matching the "
    "requested schema."
)


class _LLMStoryBeatItem(BaseModel):
    beat_number: int = Field(..., ge=1, description="1-based beat index matching the prompt.")
    chapter_label: str = Field(
        ...,
        description="Short punchy pill label (<= 38 chars, e.g. '#1 · The Wild Reveal').",
    )
    narration_script: str = Field(
        ...,
        description="Spoken host bridge introducing this clip beat (8-16 words, no emojis).",
    )


class _LLMStoryScriptResponse(BaseModel):
    story_title: str = Field(
        ...,
        description="Punchy headline for opening pill banner (<= 58 chars, no emojis).",
    )
    context_badge: str = Field(
        default="STORY BREAKDOWN",
        description="2-3 uppercase words for top-left editorial badge (<= 22 chars).",
    )
    opening_hook: str = Field(
        ...,
        description="Spoken host intro framing the whole multi-clip story (10-18 words).",
    )
    beats: list[_LLMStoryBeatItem] = Field(default_factory=list)
    closing_outro: str = Field(
        ...,
        description="Spoken host wrap-up or debate question (8-15 words).",
    )
    outro_cta: str = Field(
        default="",
        description="Short closing pill banner CTA (<= 48 chars, no hashtags).",
    )
    delivery_style: str = Field(
        default="energetic, storytelling short-form narrator with crisp pacing",
        description="Concise English TTS vocal style cue.",
    )
    youtube_title: str = Field(default="", description="Punchy Shorts title (<= 85 chars).")
    youtube_description: str = Field(
        default="", description="1-2 line description + creator credit + #shorts + tags."
    )
    tiktok_caption: str = Field(default="", description="Hook + comment question + 4-6 tags.")
    reels_caption: str = Field(default="", description="Clean IG/FB Reels caption + credit + tags.")
    hashtags: list[str] = Field(default_factory=list, description="5-8 relevant #hashtags.")


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def order_story_candidates(
    candidates_with_idx: list[tuple[int, ClipCandidate]],
    style: StoryStyle,
) -> list[tuple[int, ClipCandidate]]:
    """Order selected clips into an optimal narrative arc for `style`."""
    if style == "top_moments":
        # Ascending score so #3 -> #2 -> #1 ends on the biggest climax
        return sorted(
            candidates_with_idx,
            key=lambda pair: (pair[1].overall_score, pair[1].start_seconds),
        )
    # Chronological progression for breakdown & recap
    return sorted(candidates_with_idx, key=lambda pair: pair[1].start_seconds)


def build_story_script_prompt(
    ordered_clips: list[ClipCandidate],
    *,
    source_title: str,
    creator_name: str = "",
    style: StoryStyle = "breakdown",
    language: CaptionLanguage = "auto",
    max_evidence_seconds: float = 9.0,
    safe_mode: bool = True,
) -> str:
    """Build a structured LLM prompt generating a complete multi-clip narrated story script."""
    lang_rules: dict[CaptionLanguage, str] = {
        "auto": "Write all story fields and captions in the SAME main language as the clips.",
        "en": (
            "Write all story fields and captions in crisp, natural English "
            "(global/US Reels & Shorts audience)."
        ),
        "id": (
            "Write all story fields and captions in natural, punchy Bahasa Indonesia "
            "(gaya host santai & mengalir, bukan kaku)."
        ),
    }
    clean_creator = creator_name.strip()
    header: list[str] = [
        f"Transform these {len(ordered_clips)} moments from \"{source_title}\" into ONE cohesive "
        "Narrated Breakdown short-form video (~35-65 seconds total).",
        STORY_STYLE_GUIDANCE.get(style, STORY_STYLE_GUIDANCE["breakdown"]),
        lang_rules.get(language, lang_rules["auto"]),
    ]
    if clean_creator:
        header.append(
            f'Streamer / Creator: "{clean_creator}". Naturally mention "{clean_creator}" in '
            "`story_title`, `opening_hook`, and social captions/hashtags for viewer recognition."
        )
    header.append(
        "Script Rules:\n"
        f"- Return exactly {len(ordered_clips)} entries in `beats` with `beat_number` 1.."
        f"{len(ordered_clips)} in the exact order given below.\n"
        "- `story_title`: punchy 4-9 words (<= 55 chars), bold pill banner headline.\n"
        "- `context_badge`: 2-3 uppercase words (<= 20 chars, e.g. 'STORY BREAKDOWN', "
        "'TOP MOMENTS', 'REKAP STREAM').\n"
        "- `opening_hook`: 10-18 spoken words introducing the overarching arc & raising stakes.\n"
        "- Each beat's `chapter_label`: short pill label (<= 34 chars, e.g. '#3 · ...' for "
        "top_moments or 'Part 1: ...' for breakdown/recap).\n"
        "- Each beat's `narration_script`: 8-16 spoken words bridging into that ~"
        f"{max_evidence_seconds:.0f}s clip WITHOUT repeating its dialogue verbatim.\n"
        "- `closing_outro`: 8-15 spoken words giving a sharp takeaway or debate question.\n"
        "- `outro_cta`: concise closing banner (<= 44 chars, no hashtags).\n"
        "- Spoken narration fields must contain NO emojis, NO hashtags, NO markdown, NO URLs.\n"
        "- Also populate `youtube_title`, `youtube_description`, `tiktok_caption`, "
        "`reels_caption`, and `hashtags` for the combined story video."
    )
    if safe_mode:
        header.append(PLATFORM_SAFE_PROMPT_RULES)

    blocks: list[str] = []
    for beat_no, clip in enumerate(ordered_clips, start=1):
        blocks.append(
            f"Beat #{beat_no} (score {clip.overall_score}/10, {clip.duration_seconds:.1f}s):\n"
            f"- Title: {clip.title}\n"
            f"- Hook / line: {clip.hook_line or clip.title}\n"
            f"- Why engaging: {clip.reason}"
        )
    return "\n\n".join(header) + "\n\n" + "\n\n".join(blocks)


def _default_chapter_label(beat_no: int, total: int, title: str, style: StoryStyle) -> str:
    short_title = title.strip()[:28].rstrip(" ,;:-")
    if style == "top_moments":
        rank = max(1, total - beat_no + 1)
        return f"#{rank} · {short_title}"
    return f"Part {beat_no} · {short_title}"


def generate_story_script(
    manifest: ClipManifest,
    settings: Settings,
    *,
    style: StoryStyle = "breakdown",
    language: CaptionLanguage = "auto",
    max_evidence_seconds: float = 9.0,
    clip_indices: list[int] | None = None,
    safe_mode: bool | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 2.0,
) -> ClipManifest:
    """Generate a manifest-first `StoryScript` weaving 2-5 selected clips into one narrative."""
    use_safe = settings.safe_social_captions if safe_mode is None else safe_mode
    if clip_indices is not None:
        idx_set = set(clip_indices)
        raw_pairs = [(i, c) for i, c in enumerate(manifest.candidates) if i in idx_set]
    else:
        raw_pairs = [(i, c) for i, c in enumerate(manifest.candidates) if c.selected]

    if not raw_pairs:
        raise ValueError("Pilih minimal 1 klip (disarankan 2-4 klip) untuk menyusun Story.")

    if len(raw_pairs) > MAX_STORY_CLIPS:
        # Keep the highest-scored MAX_STORY_CLIPS before narrative ordering
        raw_pairs = sorted(raw_pairs, key=lambda p: p[1].overall_score, reverse=True)[
            :MAX_STORY_CLIPS
        ]

    ordered_pairs = order_story_candidates(raw_pairs, style)
    ordered_clips = [c for _, c in ordered_pairs]

    transcript: Transcript | None = None
    if manifest.transcript_path.is_file():
        try:
            transcript = Transcript.model_validate_json(
                manifest.transcript_path.read_text(encoding="utf-8")
            )
        except Exception:
            transcript = None

    prompt = build_story_script_prompt(
        ordered_clips,
        source_title=manifest.source.title,
        creator_name=manifest.source.channel_name or "",
        style=style,
        language=language,
        max_evidence_seconds=max_evidence_seconds,
        safe_mode=use_safe,
    )
    # Append brief spoken excerpts per beat for richer factual transitions
    excerpt_lines: list[str] = []
    for beat_no, clip in enumerate(ordered_clips, start=1):
        exc_txt = _extract_transcript_excerpt(
            transcript, clip.start_seconds, clip.end_seconds, max_chars=260
        )
        if exc_txt:
            excerpt_lines.append(f"Beat #{beat_no} spoken excerpt: {exc_txt}")
    if excerpt_lines:
        prompt += "\n\n" + "\n".join(excerpt_lines)

    genai_client = client
    if genai_client is None and settings.llm_provider == "gemini":
        genai_client = build_gemini_client(settings)

    active_model = (
        settings.gemini_model
        if (genai_client is not None or settings.llm_provider == "gemini")
        else (settings.openai_model or "")
    )
    _notify(
        progress_callback,
        f"Menyusun naskah Narrated Story ({len(ordered_clips)} klip · gaya `{style}`)...",
    )
    clean_json, _used_model = generate_structured_json(
        settings=settings,
        prompt=prompt,
        schema=_LLMStoryScriptResponse.model_json_schema(),
        system_instruction=STORY_SYSTEM_INSTRUCTION,
        active_model=active_model or None,
        client=genai_client,
        retry_delay_seconds=retry_delay_seconds,
        progress_callback=progress_callback,
    )
    if not clean_json.strip():
        raise RuntimeError("AI tidak mengembalikan naskah Story yang valid.")

    parsed = _LLMStoryScriptResponse.model_validate_json(clean_json)
    beat_by_num: dict[int, _LLMStoryBeatItem] = {b.beat_number: b for b in parsed.beats}

    beats: list[StoryBeat] = []
    total_beats = len(ordered_pairs)
    for beat_no, (cand_idx, clip) in enumerate(ordered_pairs, start=1):
        item = beat_by_num.get(beat_no)
        raw_label = (
            item.chapter_label
            if item and item.chapter_label.strip()
            else _default_chapter_label(beat_no, total_beats, clip.title, style)
        )
        raw_narr = (
            item.narration_script
            if item and item.narration_script.strip()
            else f"Next up, {clip.title}."
        )
        label_clean = _clean_spoken_script(raw_label, safe_mode=use_safe)[:42].strip()
        narr_clean = _clean_spoken_script(raw_narr, safe_mode=use_safe)
        evidence_dur = round(
            max(3.0, min(max_evidence_seconds, clip.duration_seconds)),
            2,
        )
        beats.append(
            StoryBeat(
                candidate_index=cand_idx,
                chapter_label=label_clean or _default_chapter_label(
                    beat_no, total_beats, clip.title, style
                ),
                narration_script=narr_clean,
                evidence_seconds=evidence_dur,
            )
        )

    story_title = _clean_spoken_script(parsed.story_title, safe_mode=use_safe)[:64].strip()
    if not story_title:
        story_title = manifest.source.title[:56].strip() or "Multi-Clip Story Breakdown"
    badge_clean = (
        _clean_spoken_script(parsed.context_badge, safe_mode=use_safe).upper()[:24].strip()
    )
    opening_hook = _clean_spoken_script(parsed.opening_hook, safe_mode=use_safe)
    closing_outro = _clean_spoken_script(parsed.closing_outro, safe_mode=use_safe)
    outro_cta = _clean_spoken_script(parsed.outro_cta, safe_mode=use_safe)[:54].strip()

    social_pack: SocialCaptionPack | None = None
    has_social = (
        parsed.youtube_title.strip()
        or parsed.reels_caption.strip()
        or parsed.tiktok_caption.strip()
    )
    if has_social:
        social_pack = SocialCaptionPack(
            youtube_title=(parsed.youtube_title.strip() or story_title)[:90],
            youtube_description=parsed.youtube_description.strip() or story_title,
            tiktok_caption=parsed.tiktok_caption.strip() or story_title,
            reels_caption=parsed.reels_caption.strip() or story_title,
            hashtags=_normalize_hashtags(parsed.hashtags, safe_mode=use_safe),
        )
        if use_safe:
            social_pack = sanitize_social_caption_pack(social_pack)

    story_script = StoryScript(
        style=style,
        language=language,
        story_title=story_title,
        context_badge=badge_clean or "STORY BREAKDOWN",
        opening_hook=opening_hook or f"Here is the wild breakdown from {story_title}.",
        beats=beats,
        closing_outro=closing_outro or "Which moment surprised you the most? Let us know below.",
        outro_cta=outro_cta,
        delivery_style=parsed.delivery_style.strip()
        or "energetic, storytelling short-form narrator with crisp pacing",
        social_caption=social_pack,
    )
    _notify(
        progress_callback,
        f"Naskah Story siap: '{story_script.story_title}' ({len(beats)} beat).",
    )
    return manifest.model_copy(update={"story_script": story_script})


def build_narrator_segment_ass(
    text: str,
    duration_seconds: float,
    *,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    font_name: str = "Montserrat",
    words_per_chunk: int = 4,
) -> str | None:
    """Build a crisp phrase-chunked `.ass` caption track for a narrated bridge segment."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or duration_seconds <= 0.2:
        return None

    is_vertical = play_res_y > play_res_x
    is_square = play_res_x == play_res_y
    scale_factor = 1.0 if is_vertical else (0.85 if is_square else 0.72)

    active_font = _resolve_cjk_safe_font(font_name) if _contains_cjk(cleaned) else font_name
    base_fs = max(34, int(round(56 * scale_factor)))
    margin_lr = 100 if is_vertical else 70
    margin_v = int(play_res_y * (0.31 if is_vertical else (0.14 if is_square else 0.10)))
    safe_w = max(240.0, play_res_x - 2 * margin_lr)

    words = cleaned.split()
    chunk_size = max(2, min(6, words_per_chunk))
    chunks = [
        " ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)
    ]
    total_words = max(1, len(words))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Narrator,{active_font},{base_fs},&H00FFFFFF,&H0000FFFF,&H00000000,"
            f"&H88000000,-1,0,0,0,100,100,0,0,3,12,0,2,{margin_lr},{margin_lr},{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    cursor = 0.0
    for idx, chunk in enumerate(chunks):
        share = len(chunk.split()) / total_words
        span = (
            max(0.25, duration_seconds - cursor)
            if idx == len(chunks) - 1
            else max(0.35, duration_seconds * share)
        )
        end_t = min(duration_seconds, cursor + span)
        if end_t <= cursor + 0.05:
            continue

        avg_char = max(
            8.0,
            _estimate_line_width_px("a" * 10, font_name=active_font, font_size=base_fs) / 10.0,
        )
        wrap_w = max(14, int(safe_w // avg_char))
        lines = textwrap.wrap(chunk, width=wrap_w, break_long_words=False)[:2]
        fitted_fs = _fit_font_size_to_width(
            lines,
            font_name=active_font,
            base_font_size=base_fs,
            max_width_px=safe_w,
            outline_width=12,
            min_font_size=26,
        )
        fs_tag = f"{{\\fs{fitted_fs}}}" if fitted_fs < base_fs else ""
        payload = escape_ass_text("\n".join(lines))
        events.append(
            f"Dialogue: 1,{format_ass_time(cursor)},{format_ass_time(end_t)},"
            f"Narrator,,0,0,0,,{fs_tag}{payload}"
        )
        cursor = end_t

    return (header + "\n" + "\n".join(events) + "\n") if events else None


def _build_master_overlay_ass(
    *,
    badge_text: str,
    watermark_text: str,
    duration_seconds: float,
    options: RenderOptions,
    play_res_x: int,
    play_res_y: int,
) -> str | None:
    """Build master `.ass` containing one continuous editorial badge & optional text watermark."""
    wants_badge = options.show_editorial_badge and bool(badge_text.strip())
    wants_wm = (
        options.watermark_enabled
        and options.watermark_type == "text"
        and bool(watermark_text.strip())
    )
    if not wants_badge and not wants_wm:
        return None

    is_vertical = play_res_y > play_res_x
    scale_factor = 1.0 if is_vertical else (0.85 if play_res_x == play_res_y else 0.72)
    badge_fs = max(24, int(round(32 * scale_factor)))
    badge_mv = int(play_res_y * (0.075 if is_vertical else 0.05))
    wm_font = options.title_font.strip() or "Montserrat"
    wm_fs = max(24, int((play_res_x * (options.watermark_scale_percent / 100.0)) * 0.24))
    align_map = {
        "bottom_left": 1,
        "bottom_right": 3,
        "center": 5,
        "top_left": 7,
        "top_right": 9,
    }
    wm_align = align_map.get(options.watermark_position, 9)
    alpha = max(0, min(255, int(round((1.0 - options.watermark_opacity) * 255))))
    wm_pri = f"&H{alpha:02X}FFFFFF"
    wm_out = f"&H{min(255, int(alpha * 1.1)):02X}000000"

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: EditorialBadge,Montserrat,{badge_fs},&H00FFFFFF,&H00FFFFFF,&H001429F2,"
            f"&H001429F2,-1,0,0,0,100,100,1,0,3,10,0,7,48,48,{badge_mv},1",
            f"Style: Watermark,{wm_font},{wm_fs},{wm_pri},{wm_pri},{wm_out},&HFF000000,"
            f"-1,0,0,0,100,100,0,0,1,3,1,{wm_align},48,48,48,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    events: list[str] = []
    end_ts = format_ass_time(max(0.2, duration_seconds))
    if wants_badge:
        events.append(
            f"Dialogue: 4,0:00:00.00,{end_ts},EditorialBadge,,0,0,0,,"
            f"{escape_ass_text(badge_text.strip().upper())}"
        )
    if wants_wm:
        events.append(
            f"Dialogue: 3,0:00:00.00,{end_ts},Watermark,,0,0,0,,"
            f"{escape_ass_text(watermark_text.strip())}"
        )
    return header + "\n" + "\n".join(events) + "\n"


def _synthesize_story_vo_safe(
    text: str,
    temp_dir: Path,
    settings: Settings,
    *,
    use_tts: bool,
    voice: str,
    style: str,
    ffprobe_bin: str | None,
    progress_callback: ProgressCallback | None,
) -> tuple[Path | None, float]:
    """Synthesize TTS WAV when enabled, falling back smoothly to timed reading pace."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return None, 2.5
    est_dur = round(max(2.2, min(7.5, len(cleaned.split()) / 2.6 + 0.35)), 3)
    if not use_tts:
        return None, est_dur
    try:
        return synthesize_commentary_audio(
            cleaned,
            temp_dir,
            settings,
            voice=voice,  # type: ignore[arg-type]
            style=style,
            ffprobe_bin=ffprobe_bin,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        _notify(
            progress_callback,
            f"Suara TTS dilewati ({exc}); menggunakan durasi narasi teks ({est_dur:.1f} dtk).",
        )
        return None, est_dur


def _run_ffmpeg_checked(cmd: list[str], *, label: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-10:])
        raise RuntimeError(f"FFmpeg gagal pada '{label}' (exit {res.returncode}):\n{tail}")


def _render_narrated_bridge_segment(
    *,
    source_video: Path,
    clip_start: float,
    clip_end: float,
    output_path: Path,
    banner_text: str,
    narration_text: str,
    vo_path: Path | None,
    vo_duration: float,
    options: RenderOptions,
    play_w: int,
    play_h: int,
    temp_dir: Path,
    seg_stem: str,
    fonts_dir: Path | None,
    ffmpeg_exe: str,
    encoder_args: tuple[str, ...],
) -> float:
    """Render one uniform narrated bridge segment (visual teaser + pill + narrator + ducking)."""
    seg_dur = round(max(2.0, vo_duration + (0.22 if vo_path else 0.0)), 3)

    pill_style = (
        options.hook_banner_style
        if options.hook_banner_style != "dark_box"
        else "white_pill"
    )
    pill_png, _bw, bh = render_pill_hook_banner_png(
        text=banner_text,
        style=pill_style,
        output_path=temp_dir / f"{seg_stem}_pill.png",
        play_res_x=play_w,
        play_res_y=play_h,
        font_name=options.title_font.strip() or "Inter",
        font_size=options.title_font_size,
        fonts_dir=fonts_dir,
        max_lines=2,
    )
    ass_path: Path | None = None
    ass_text = build_narrator_segment_ass(
        narration_text,
        seg_dur,
        play_res_x=play_w,
        play_res_y=play_h,
        font_name=options.caption_font.strip() or "Montserrat",
    )
    if ass_text:
        ass_path = temp_dir / f"{seg_stem}.ass"
        ass_path.write_text(ass_text, encoding="utf-8")

    fc_base, simple_base, _ = build_layout_filter(
        options.layout,
        facecam_position=options.facecam_position,
        ass_path=None,
        fonts_dir=fonts_dir,
        crop_x_percent=options.crop_x_percent,
    )

    extra_inputs: list[Path] = [pill_png]
    pill_idx = 1
    vo_idx: int | None = None
    if vo_path is not None and vo_path.is_file():
        vo_idx = 2
        extra_inputs.append(vo_path)

    fc_parts: list[str] = []
    if fc_base:
        lay_fc = (
            fc_base[: -len("[vout]")] + "[v_lay]"
            if fc_base.endswith("[vout]")
            else fc_base
        )
        fc_parts.append(lay_fc)
    elif simple_base:
        fc_parts.append(f"[0:v]{simple_base}[v_lay]")
    else:
        fc_parts.append(
            f"[0:v]scale={play_w}:{play_h}:force_original_aspect_ratio=increase,"
            f"crop={play_w}:{play_h},setsar=1[v_lay]"
        )

    zw = max(play_w, int(round(play_w * 1.08 / 2.0) * 2))
    zh = max(play_h, int(round(play_h * 1.08 / 2.0) * 2))
    v_chain = (
        f"[v_lay]fps=30,tpad=stop_mode=clone:stop_duration={seg_dur + 2.0:.2f},"
        f"trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS,"
        f"scale={zw}:{zh},crop={play_w}:{play_h},setsar=1,"
        "eq=brightness=-0.06:contrast=1.06:saturation=1.06"
    )
    if ass_path is not None:
        v_chain += f",{_build_ass_clause(ass_path, fonts_dir=fonts_dir)}"
    fc_parts.append(f"{v_chain}[v_pre]")

    if options.title_y_percent is not None:
        raw_y = int(round(play_h * (options.title_y_percent / 100.0)))
    elif options.layout == "vertical_split" and play_h > play_w:
        # Anchor cleanly below the 720px facecam seam so face/mouth stay unobstructed
        raw_y = 736
    else:
        raw_y = int(round(play_h * (0.14 if play_h > play_w else 0.08)))
    pill_y = max(8, min(max(8, play_h - bh - 8), raw_y))
    fc_parts.append(
        f"[v_pre][{pill_idx}:v]overlay=(W-w)/2:{pill_y}:format=auto:eof_action=repeat[vout]"
    )

    fade = build_audio_edge_fade_clause(seg_dur, fade_seconds=0.03)
    fade_tail = f",{fade}" if fade else ""
    duck_vol = min(0.28, max(0.05, options.voiceover_duck_volume))
    fc_parts.append(
        f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
        f"apad=whole_dur={seg_dur:.3f},atrim=duration={seg_dur:.3f},"
        f"asetpts=PTS-STARTPTS,volume={duck_vol:.3f}[a_duck]"
    )
    if vo_idx is not None:
        fc_parts.append(
            f"[{vo_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"apad=whole_dur={seg_dur:.3f},atrim=duration={seg_dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume={options.voiceover_volume:.3f}[a_vo]"
        )
        fc_parts.append(
            f"[a_duck][a_vo]amix=inputs=2:duration=first:dropout_transition=0:"
            f"normalize=0{fade_tail}[aout]"
        )
    else:
        fc_parts.append(f"[a_duck]anull{fade_tail}[aout]")

    cmd = [ffmpeg_exe, "-y", "-ss", f"{max(0.0, clip_start):.3f}", "-i", str(source_video)]
    for path in extra_inputs:
        cmd.extend(["-i", str(path)])
    cmd.extend(
        [
            "-t",
            f"{seg_dur:.3f}",
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *encoder_args,
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    try:
        _run_ffmpeg_checked(cmd, label=seg_stem)
    finally:
        for tmp in (pill_png, ass_path):
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return seg_dur


def _render_evidence_segment(
    *,
    source_video: Path,
    cut_start: float,
    cut_end: float,
    candidate: ClipCandidate,
    output_path: Path,
    options: RenderOptions,
    settings: Settings,
    transcript: Transcript | None,
    temp_dir: Path,
    seg_stem: str,
    beat_idx: int,
    fonts_dir: Path | None,
    yunet_model: Path | None,
    ffmpeg_exe: str,
    encoder_args: tuple[str, ...],
    progress_callback: ProgressCallback | None,
) -> float:
    """Render one crisp evidence clip segment with Karaoke subtitles (master FX applied later)."""
    ev_dur = round(max(0.5, cut_end - cut_start), 3)
    ev_cand = candidate.model_copy(
        update={
            "end_seconds": round(candidate.start_seconds + ev_dur, 3),
        }
    )

    clip_transcript = transcript
    gemini_translated = False
    if candidate.subtitle_override:
        clip_transcript = Transcript(language="auto", segments=candidate.subtitle_override)
    elif options.caption_style != "none" and options.subtitle_source == "gemini_audio":
        try:
            g_tr = transcribe_clip_with_gemini_audio(
                source_video,
                cut_start,
                cut_end,
                settings,
                time_offset_seconds=ev_cand.start_seconds,
                include_english_translation=(
                    options.subtitle_translation != "none"
                    and options.subtitle_target_language == "en"
                ),
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
            if g_tr.segments:
                clip_transcript = g_tr
                gemini_translated = (
                    options.subtitle_translation != "none"
                    and options.subtitle_target_language == "en"
                )
        except Exception:
            pass
    elif options.caption_style != "none" and options.subtitle_source == "whisper":
        try:
            w_tr = transcribe_clip_slice(
                source_video,
                cut_start,
                cut_end,
                settings,
                time_offset_seconds=ev_cand.start_seconds,
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
            if w_tr.segments:
                clip_transcript = w_tr
        except Exception:
            pass

    if (
        options.caption_style != "none"
        and options.subtitle_translation != "none"
        and clip_transcript is not None
        and not gemini_translated
    ):
        try:
            clip_transcript = translate_clip_transcript(
                clip_transcript,
                settings,
                target_language=options.subtitle_target_language,
                clip_start=ev_cand.start_seconds,
                clip_end=ev_cand.end_seconds,
                media_path=source_video,
                cut_start=cut_start,
                cut_end=cut_end,
                time_offset_seconds=ev_cand.start_seconds,
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
        except Exception:
            pass

    dynamic_crop_x: str | None = None
    custom_facecam_crop: str | None = None
    if (
        options.enable_face_tracking
        and options.crop_x_percent is None
        and options.layout in {"vertical_crop", "square_crop"}
    ):
        dynamic_crop_x = track_face_crop_expression(
            source_video, cut_start, cut_end, yunet_model_path=yunet_model
        )
    if options.layout == "vertical_split" and options.facecam_position == "auto":
        box = detect_facecam_region(source_video, cut_start, cut_end, yunet_model_path=yunet_model)
        if box is not None:
            custom_facecam_crop = box.to_ffmpeg_crop()

    pre_filter = ""
    if options.color_grade != "none" or options.auto_hdr_tonemap:
        pre_filter = resolve_video_pre_filter(
            source_video,
            cut_start,
            ev_dur,
            color_grade=options.color_grade,
            auto_hdr_tonemap=options.auto_hdr_tonemap,
            ffmpeg_bin=ffmpeg_exe,
            ffprobe_bin=settings.resolve_ffprobe_bin(),
        )

    # Disable master-level layers inside individual evidence segments
    seg_opts = options.model_copy(
        update={
            "show_opening_hook": False,
            "watermark_enabled": False,
            "bgm_enabled": False,
            "hook_sfx_enabled": False,
            "show_progress_bar": False,
            "show_editorial_badge": False,
            "show_source_badge": False,
            "voiceover_source": "none",
            "enable_audio_edge_fades": True,
        }
    )
    plan = build_render_plan(
        candidate=ev_cand,
        options=seg_opts,
        transcript=clip_transcript,
        temp_dir=temp_dir,
        clip_index=90 + beat_idx,
        fonts_dir=fonts_dir,
        dynamic_crop_x_expr=dynamic_crop_x,
        custom_facecam_crop=custom_facecam_crop,
        audio_loudnorm=False,
        video_pre_filter=pre_filter,
    )

    cmd = [ffmpeg_exe, "-y", "-ss", f"{max(0.0, cut_start):.3f}", "-i", str(source_video)]
    for pre_args, extra_path in plan.extra_inputs:
        cmd.extend(pre_args)
        cmd.extend(["-i", str(extra_path)])
    cmd.extend(["-t", f"{ev_dur:.3f}"])
    if plan.filter_complex:
        fc_raw = plan.filter_complex
        cmd.extend(["-filter_complex", fc_raw, "-map", plan.map_video_label])
        if plan.map_audio_label and plan.map_audio_label.startswith("["):
            cmd.extend(["-map", plan.map_audio_label])
        else:
            cmd.extend(["-map", "0:a?"])
    elif plan.video_filter:
        cmd.extend(["-vf", plan.video_filter])
    if plan.audio_filter and not (
        plan.filter_complex and (plan.map_audio_label or "").startswith("[")
    ):
        cmd.extend(["-af", plan.audio_filter])
    cmd.extend(
        [
            *encoder_args,
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    try:
        _run_ffmpeg_checked(cmd, label=seg_stem)
    finally:
        for tmp in (plan.ass_path, plan.hook_banner_path):
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return ev_dur


def _master_story_segments(
    *,
    segment_paths: list[Path],
    output_path: Path,
    total_duration: float,
    story_script: StoryScript,
    options: RenderOptions,
    settings: Settings,
    temp_dir: Path,
    play_w: int,
    play_h: int,
    fonts_dir: Path | None,
    ffmpeg_exe: str,
    encoder_args: tuple[str, ...],
    source_channel_name: str = "",
) -> None:
    """Concatenate uniform segments + apply one continuous BGM/SFX/progress bar/badge/watermark."""
    concat_list = temp_dir / f"{output_path.stem}_story_concat.txt"
    lines = [
        "file '" + p.resolve().as_posix().replace("'", "'\\''") + "'"
        for p in segment_paths
    ]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    master_ass_path: Path | None = None
    master_ass = _build_master_overlay_ass(
        badge_text=options.editorial_badge_text.strip() or story_script.context_badge,
        watermark_text=options.watermark_text,
        duration_seconds=total_duration,
        options=options,
        play_res_x=play_w,
        play_res_y=play_h,
    )
    if master_ass:
        master_ass_path = temp_dir / f"{output_path.stem}_master.ass"
        master_ass_path.write_text(master_ass, encoding="utf-8")

    extra_inputs: list[tuple[list[str], Path]] = []
    next_idx = 1

    wm_idx: int | None = None
    if (
        options.watermark_enabled
        and options.watermark_type == "image"
        and options.watermark_image_path is not None
        and options.watermark_image_path.is_file()
    ):
        wm_idx = next_idx
        extra_inputs.append(([], options.watermark_image_path))
        next_idx += 1

    sb_path: Path | None = None
    sb_idx: int | None = None
    sb_label = options.source_badge_text.strip() or source_channel_name.strip()
    if options.show_source_badge and sb_label:
        sb_path, _sbw, _sbh = render_source_badge_png(
            sb_label,
            temp_dir / f"{output_path.stem}_source_badge.png",
            play_res_x=play_w,
            play_res_y=play_h,
            fonts_dir=fonts_dir,
        )
        sb_idx = next_idx
        extra_inputs.append(([], sb_path))
        next_idx += 1

    bgm_idx: int | None = None
    if (
        options.bgm_enabled
        and options.bgm_path is not None
        and options.bgm_path.is_file()
        and options.bgm_volume > 0.0
    ):
        bgm_idx = next_idx
        bgm_pre = ["-stream_loop", "-1"]
        if options.bgm_start_offset > 0.0:
            bgm_pre.extend(["-ss", f"{options.bgm_start_offset:.3f}"])
        extra_inputs.append((bgm_pre, options.bgm_path))
        next_idx += 1

    sfx_idx: int | None = None
    if (
        options.hook_sfx_enabled
        and options.hook_sfx_path is not None
        and options.hook_sfx_path.is_file()
        and options.hook_sfx_volume > 0.0
    ):
        sfx_idx = next_idx
        extra_inputs.append(([], options.hook_sfx_path))
        next_idx += 1

    fc_parts: list[str] = []
    base_v = "[0:v]"
    if master_ass_path is not None:
        fc_parts.append(f"{base_v}{_build_ass_clause(master_ass_path, fonts_dir=fonts_dir)}[v_m1]")
        base_v = "[v_m1]"
    if options.show_progress_bar:
        bar_color = _sanitize_ffmpeg_color(options.progress_bar_color)
        bar_h = 10 if play_h >= 1200 else 7
        fc_parts.append(
            f"color=c={bar_color}:s={play_w}x{bar_h}:r=30:d={total_duration:.3f}[pbar]"
        )
        fc_parts.append(
            f"{base_v}[pbar]overlay=x='-W+W*t/{total_duration:.3f}':y=0:shortest=1[v_m2]"
        )
        base_v = "[v_m2]"
    if wm_idx is not None:
        wm_w = max(48, int(play_w * (options.watermark_scale_percent / 100.0)))
        coords = _watermark_overlay_coords(options.watermark_position)
        fc_parts.append(
            f"[{wm_idx}:v]format=rgba,scale={wm_w}:-1,"
            f"colorchannelmixer=aa={options.watermark_opacity:.2f}[wm_img];"
            f"{base_v}[wm_img]overlay={coords}:format=auto:eof_action=repeat[v_wm]"
        )
        base_v = "[v_wm]"
    if sb_idx is not None:
        sb_margin_b = (
            116
            if (options.watermark_enabled and options.watermark_position == "bottom_left")
            else 42
        )
        fc_parts.append(
            f"{base_v}[{sb_idx}:v]"
            f"overlay=36:H-h-{sb_margin_b}:format=auto:eof_action=repeat[v_sb]"
        )
        base_v = "[v_sb]"
    if base_v != "[0:v]":
        fc_parts.append(f"{base_v}null[vout]")
        base_v = "[vout]"

    mix_labels = ["[a_story]"]
    fc_parts.append("[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a_story]")
    if bgm_idx is not None:
        fade_out_st = max(0.0, total_duration - 1.2)
        fc_parts.append(
            f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=duration={total_duration:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={fade_out_st:.3f}:d=1.200,"
            f"volume={options.bgm_volume:.3f}[a_bgm]"
        )
        mix_labels.append("[a_bgm]")
    if sfx_idx is not None:
        fc_parts.append(
            f"[{sfx_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=duration={min(total_duration, 6.0):.3f},asetpts=PTS-STARTPTS,"
            f"volume={options.hook_sfx_volume:.3f}[a_sfx]"
        )
        mix_labels.append("[a_sfx]")

    use_one_pass_ln = settings.audio_loudnorm and not options.two_pass_loudnorm
    ln_tail = ",loudnorm=I=-14:TP=-1.5:LRA=11" if use_one_pass_ln else ""
    if len(mix_labels) == 1:
        fc_parts.append(f"[a_story]anull{ln_tail}[aout]")
    else:
        fc_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
            f"duration=first:dropout_transition=2:normalize=0{ln_tail}[aout]"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
    for pre_args, path in extra_inputs:
        cmd.extend(pre_args)
        cmd.extend(["-i", str(path)])
    cmd.extend(
        [
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            base_v if base_v == "[vout]" else "0:v",
            "-map",
            "[aout]",
            *encoder_args,
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    try:
        _run_ffmpeg_checked(cmd, label="story_master")
    finally:
        for tmp in (concat_list, master_ass_path, sb_path):
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    if options.two_pass_loudnorm and settings.audio_loudnorm:
        apply_two_pass_loudnorm(output_path, ffmpeg_bin=ffmpeg_exe)


def render_narrated_story(
    manifest: ClipManifest,
    settings: Settings,
    *,
    manifest_path: Path | None = None,
    render_options: RenderOptions | None = None,
    clip_indices: list[int] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Path, float, ClipManifest]:
    """Assemble 2-5 clips into one cohesive Narrated Breakdown / Multi-Clip Story MP4."""
    options = render_options or RenderOptions(render_mode="narrated_story")
    cfg = settings
    cfg.ensure_directories()

    if clip_indices is not None:
        idx_set = set(clip_indices)
        selected_pairs = [(i, c) for i, c in enumerate(manifest.candidates) if i in idx_set]
    else:
        selected_pairs = [(i, c) for i, c in enumerate(manifest.candidates) if c.selected]

    if not selected_pairs:
        raise ValueError("Pilih minimal 1 klip untuk merender Narrated Story.")

    selected_idx_set = {i for i, _ in selected_pairs}
    active_manifest = manifest
    script = active_manifest.story_script
    needs_script = (
        script is None
        or not script.beats
        or any(
            b.candidate_index >= len(active_manifest.candidates)
            or b.candidate_index not in selected_idx_set
            for b in script.beats
        )
    )
    if needs_script:
        active_manifest = generate_story_script(
            active_manifest,
            cfg,
            style=options.story_style,
            language=options.voiceover_language,
            max_evidence_seconds=options.story_clip_max_seconds,
            clip_indices=[i for i, _ in selected_pairs],
            safe_mode=cfg.safe_social_captions,
            progress_callback=progress_callback,
        )
        script = active_manifest.story_script
        if manifest_path is not None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(active_manifest.model_dump_json(indent=2), encoding="utf-8")

    assert script is not None and script.beats

    ffmpeg_exe = ensure_ffmpeg_available(cfg)
    ffprobe_bin = cfg.resolve_ffprobe_bin()
    encoder_spec = resolve_video_encoder(
        ffmpeg_exe,
        preference=options.hardware_encoder,
        prefer_hardware=cfg.use_hardware_encoder,
    )
    fonts_dir = cfg.resolve_fonts_dir()
    yunet_model = cfg.resolve_yunet_model()
    cookies_file = cfg.resolve_cookies_file()
    play_w, play_h = _layout_dimensions(options.layout)
    stem = active_manifest.source.video_id or active_manifest.source.local_path.stem

    transcript: Transcript | None = None
    if options.caption_style != "none" and active_manifest.transcript_path.is_file():
        try:
            transcript = Transcript.model_validate_json(
                active_manifest.transcript_path.read_text(encoding="utf-8")
            )
        except Exception:
            transcript = None

    cached_full = (
        _find_cached_video(cfg.inputs_dir, stem)
        if active_manifest.source.is_audio_only
        else None
    )

    temp_files: list[Path] = []
    segment_paths: list[Path] = []
    total_dur = 0.0
    beat_media: dict[int, tuple[Path, float, float]] = {}

    try:
        # 1. Fetch/resolve media slice ONCE per beat
        for beat_no, beat in enumerate(script.beats, start=1):
            cand = active_manifest.candidates[beat.candidate_index]
            if cached_full is not None:
                beat_media[beat.candidate_index] = (
                    cached_full,
                    cand.start_seconds,
                    cand.end_seconds,
                )
            elif (
                active_manifest.source.is_audio_only
                and active_manifest.source.source_type == "youtube"
            ):
                sec_path, sec_offset = download_video_section(
                    active_manifest.source.original_input,
                    cand.start_seconds,
                    cand.end_seconds,
                    cfg.temp_dir,
                    section_stem=f"{stem}_story_beat{beat_no:02d}",
                    video_duration=active_manifest.source.duration_seconds,
                    ffmpeg_bin=cfg.ffmpeg_bin,
                    cookies_file=cookies_file,
                    progress_callback=progress_callback,
                )
                temp_files.append(sec_path)
                rel_s = max(0.0, cand.start_seconds - sec_offset)
                rel_e = max(rel_s + 0.5, cand.end_seconds - sec_offset)
                beat_media[beat.candidate_index] = (sec_path, rel_s, rel_e)
            else:
                beat_media[beat.candidate_index] = (
                    active_manifest.source.local_path,
                    cand.start_seconds,
                    cand.end_seconds,
                )

        # 2. Opening Story Intro (visual climax preview from final beat + story_title pill + VO)
        climax_beat = script.beats[-1]
        climax_cand = active_manifest.candidates[climax_beat.candidate_index]
        climax_src, climax_s, climax_e = beat_media[climax_beat.candidate_index]

        _notify(progress_callback, "Merender segmen Intro Story (Host + Judul)...")
        intro_vo, intro_dur = _synthesize_story_vo_safe(
            script.opening_hook,
            cfg.temp_dir,
            cfg,
            use_tts=options.story_enable_tts,
            voice=options.voiceover_voice,
            style=script.delivery_style,
            ffprobe_bin=ffprobe_bin,
            progress_callback=progress_callback,
        )
        if intro_vo is not None:
            temp_files.append(intro_vo)
        t_rel, _ = select_teaser_window(
            clip_start=climax_cand.start_seconds,
            clip_end=climax_cand.end_seconds,
            desired_duration=intro_dur + 0.25,
            excitement_peaks=active_manifest.source.excitement_peaks,
            heatmap=active_manifest.source.heatmap,
        )
        intro_mp4 = cfg.temp_dir / f"{stem}_story_seg00_intro.mp4"
        temp_files.append(intro_mp4)
        total_dur += _render_narrated_bridge_segment(
            source_video=climax_src,
            clip_start=min(climax_e - 0.5, climax_s + t_rel),
            clip_end=climax_e,
            output_path=intro_mp4,
            banner_text=script.story_title,
            narration_text=script.opening_hook,
            vo_path=intro_vo,
            vo_duration=intro_dur,
            options=options,
            play_w=play_w,
            play_h=play_h,
            temp_dir=cfg.temp_dir,
            seg_stem=f"{stem}_story_intro",
            fonts_dir=fonts_dir,
            ffmpeg_exe=ffmpeg_exe,
            encoder_args=encoder_spec.ffmpeg_args,
            source_channel_name=active_manifest.source.channel_name or "",
        )
        segment_paths.append(intro_mp4)

        # 3. For each beat: [Narrated Bridge Teaser] -> [Tight Evidence Clip + Karaoke]
        for beat_no, beat in enumerate(script.beats, start=1):
            cand = active_manifest.candidates[beat.candidate_index]
            src_path, cut_s, cut_e = beat_media[beat.candidate_index]
            full_len = max(0.6, cut_e - cut_s)
            ev_len = min(full_len, min(options.story_clip_max_seconds, beat.evidence_seconds))

            _notify(
                progress_callback,
                f"Merender Beat {beat_no}/{len(script.beats)}: {beat.chapter_label}...",
            )
            b_vo, b_dur = _synthesize_story_vo_safe(
                beat.narration_script,
                cfg.temp_dir,
                cfg,
                use_tts=options.story_enable_tts,
                voice=options.voiceover_voice,
                style=script.delivery_style,
                ffprobe_bin=ffprobe_bin,
                progress_callback=progress_callback,
            )
            if b_vo is not None:
                temp_files.append(b_vo)
            # Pick teaser frame from the latter part of the clip when long enough
            bridge_offset = (
                min(full_len * 0.55, max(0.0, full_len - 3.0))
                if full_len > ev_len + 2.5
                else 0.0
            )
            bridge_s = cut_s + bridge_offset
            bridge_mp4 = cfg.temp_dir / f"{stem}_story_beat{beat_no:02d}_bridge.mp4"
            temp_files.append(bridge_mp4)
            total_dur += _render_narrated_bridge_segment(
                source_video=src_path,
                clip_start=bridge_s,
                clip_end=cut_e,
                output_path=bridge_mp4,
                banner_text=beat.chapter_label,
                narration_text=beat.narration_script,
                vo_path=b_vo,
                vo_duration=b_dur,
                options=options,
                play_w=play_w,
                play_h=play_h,
                temp_dir=cfg.temp_dir,
                seg_stem=f"{stem}_story_b{beat_no:02d}_br",
                fonts_dir=fonts_dir,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
            )
            segment_paths.append(bridge_mp4)

            ev_mp4 = cfg.temp_dir / f"{stem}_story_beat{beat_no:02d}_evidence.mp4"
            temp_files.append(ev_mp4)
            total_dur += _render_evidence_segment(
                source_video=src_path,
                cut_start=cut_s,
                cut_end=min(cut_e, cut_s + ev_len),
                candidate=cand,
                output_path=ev_mp4,
                options=options,
                settings=cfg,
                transcript=transcript,
                temp_dir=cfg.temp_dir,
                seg_stem=f"{stem}_story_b{beat_no:02d}_ev",
                beat_idx=beat_no,
                fonts_dir=fonts_dir,
                yunet_model=yunet_model,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
                progress_callback=progress_callback,
            )
            segment_paths.append(ev_mp4)

        # 4. Closing Outro (wrap-up VO + CTA pill)
        if script.closing_outro.strip():
            _notify(progress_callback, "Merender segmen Outro Story...")
            out_vo, out_dur = _synthesize_story_vo_safe(
                script.closing_outro,
                cfg.temp_dir,
                cfg,
                use_tts=options.story_enable_tts,
                voice=options.voiceover_voice,
                style=script.delivery_style,
                ffprobe_bin=ffprobe_bin,
                progress_callback=progress_callback,
            )
            if out_vo is not None:
                temp_files.append(out_vo)
            outro_mp4 = cfg.temp_dir / f"{stem}_story_seg99_outro.mp4"
            temp_files.append(outro_mp4)
            outro_s = max(
                climax_s,
                climax_e - min(out_dur + 1.0, max(1.0, climax_e - climax_s)),
            )
            total_dur += _render_narrated_bridge_segment(
                source_video=climax_src,
                clip_start=outro_s,
                clip_end=climax_e,
                output_path=outro_mp4,
                banner_text=script.outro_cta or script.story_title,
                narration_text=script.closing_outro,
                vo_path=out_vo,
                vo_duration=out_dur,
                options=options,
                play_w=play_w,
                play_h=play_h,
                temp_dir=cfg.temp_dir,
                seg_stem=f"{stem}_story_outro",
                fonts_dir=fonts_dir,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
            )
            segment_paths.append(outro_mp4)

        # 5. Seamless master pass (continuous BGM + SFX + Progress Bar + Badge + Watermark + LUFS)
        prefix_part = (
            f"{sanitize_filename(options.file_name_prefix, max_length=24)}_"
            if options.file_name_prefix.strip()
            else ""
        )
        suffix_part = (
            f"_{sanitize_filename(options.file_name_suffix, max_length=24)}"
            if options.file_name_suffix.strip()
            else ""
        )
        slug = sanitize_filename(script.story_title)
        out_mp4 = cfg.outputs_dir / f"{prefix_part}{stem}_story_{slug}{suffix_part}.mp4"
        _notify(
            progress_callback,
            f"Menggabungkan & mastering Narrated Story ({len(segment_paths)} segmen · "
            f"~{total_dur:.1f} dtk)...",
        )
        _master_story_segments(
            segment_paths=segment_paths,
            output_path=out_mp4,
            total_duration=total_dur,
            story_script=script,
            options=options,
            settings=cfg,
            temp_dir=cfg.temp_dir,
            play_w=play_w,
            play_h=play_h,
            fonts_dir=fonts_dir,
            ffmpeg_exe=ffmpeg_exe,
            encoder_args=encoder_spec.ffmpeg_args,
            source_channel_name=active_manifest.source.channel_name or "",
        )

        if script.social_caption is not None:
            sidecar = out_mp4.with_suffix(".caption.txt")
            sidecar.write_text(
                script.social_caption.to_copy_text(clip_title=script.story_title),
                encoding="utf-8",
            )

        _notify(
            progress_callback,
            f"Narrated Story selesai: `{out_mp4.name}` ({total_dur:.1f} dtk)",
        )
        return out_mp4, round(total_dur, 3), active_manifest
    finally:
        for tmp in temp_files:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
