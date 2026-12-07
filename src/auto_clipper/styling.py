"""Vertical 9:16 layouts, opening hook banner, and word-by-word karaoke ASS captions."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

from auto_clipper.models import (
    CaptionStyle,
    ClipCandidate,
    FacecamPosition,
    LayoutMode,
    RenderOptions,
    Transcript,
    WordTimestamp,
)


@dataclass(frozen=True)
class CaptionTheme:
    """ASS styling palette (colors in ASS `&HAABBGGRR` hex format)."""

    font_name: str
    font_size: int
    primary_color: str
    active_color: str
    outline_color: str
    outline_width: int
    shadow: int
    uppercase: bool


CAPTION_THEMES: dict[CaptionStyle, CaptionTheme] = {
    "hormozi": CaptionTheme(
        font_name="Arial Black",
        font_size=76,
        primary_color="&H00FFFFFF",
        active_color="&H0000FFFF",  # bright yellow
        outline_color="&H00000000",
        outline_width=6,
        shadow=3,
        uppercase=True,
    ),
    "mrbeast": CaptionTheme(
        font_name="Impact",
        font_size=82,
        primary_color="&H00FFFFFF",
        active_color="&H003CFF4D",  # bright green
        outline_color="&H00000000",
        outline_width=7,
        shadow=4,
        uppercase=True,
    ),
    "neon": CaptionTheme(
        font_name="Arial Black",
        font_size=74,
        primary_color="&H00F5F5F5",
        active_color="&H00FFFF00",  # electric cyan
        outline_color="&H00550055",
        outline_width=6,
        shadow=3,
        uppercase=True,
    ),
    "clean": CaptionTheme(
        font_name="Arial",
        font_size=62,
        primary_color="&H00FFFFFF",
        active_color="&H0000D7FF",  # warm gold
        outline_color="&H00101010",
        outline_width=4,
        shadow=2,
        uppercase=False,
    ),
}


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp `H:MM:SS.cs`."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape special ASS control characters."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path safely for FFmpeg `ass='...'` filter arguments on all OSes."""
    posix = path.resolve().as_posix()
    # Escape Windows drive colon and single quotes for FFmpeg filter parser
    escaped = posix.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    return escaped


def extract_clip_words(
    transcript: Transcript | None,
    clip_start: float,
    clip_end: float,
) -> list[WordTimestamp]:
    """Extract words inside `[clip_start, clip_end]` shifted to relative clip time `[0, dur]`."""
    if transcript is None or not transcript.segments:
        return []

    clip_duration = max(0.1, clip_end - clip_start)
    rel_words: list[WordTimestamp] = []

    for seg in transcript.segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue

        if seg.words:
            for w in seg.words:
                if w.end <= clip_start or w.start >= clip_end:
                    continue
                cleaned = w.word.strip()
                if not cleaned:
                    continue
                r_start = max(0.0, w.start - clip_start)
                r_end = min(clip_duration, max(r_start + 0.05, w.end - clip_start))
                rel_words.append(
                    WordTimestamp(start=round(r_start, 3), end=round(r_end, 3), word=cleaned)
                )
        else:
            # Estimate evenly spaced word timings when only segment timestamps exist
            tokens = seg.text.strip().split()
            if not tokens:
                continue
            ov_start = max(clip_start, seg.start)
            ov_end = min(clip_end, seg.end)
            span = max(0.15, ov_end - ov_start)
            per_word = span / len(tokens)
            for idx, tok in enumerate(tokens):
                r_start = max(0.0, (ov_start - clip_start) + idx * per_word)
                r_end = min(clip_duration, max(r_start + 0.05, r_start + per_word))
                rel_words.append(
                    WordTimestamp(start=round(r_start, 3), end=round(r_end, 3), word=tok)
                )

    return rel_words


def _group_karaoke_words(
    words: list[WordTimestamp],
    *,
    max_words: int = 3,
    max_gap_seconds: float = 0.65,
) -> list[list[WordTimestamp]]:
    """Group words into natural caption lines, breaking cleanly on punctuation & pauses."""
    groups: list[list[WordTimestamp]] = []
    bucket: list[WordTimestamp] = []
    limit = max(1, max_words)

    for w in words:
        if bucket:
            gap = w.start - bucket[-1].end
            if len(bucket) >= limit or gap > max_gap_seconds:
                groups.append(bucket)
                bucket = []
        bucket.append(w)
        # End the caption line cleanly after sentence/clause punctuation
        if w.word.endswith((".", "!", "?", ";")):
            groups.append(bucket)
            bucket = []

    if bucket:
        groups.append(bucket)
    return groups


def build_ass_script(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> str | None:
    """Build a complete `.ass` subtitle + opening hook banner script, or None if unused."""
    wants_captions = options.caption_style != "none"
    wants_hook = options.show_opening_hook and bool(
        (candidate.hook_line or candidate.title).strip()
    )
    if not wants_captions and not wants_hook:
        return None

    theme = CAPTION_THEMES.get(options.caption_style, CAPTION_THEMES["hormozi"])
    is_vertical = play_res_y > play_res_x
    scale_factor = 1.0 if is_vertical else 0.72
    cap_font_size = max(32, int(theme.font_size * scale_factor))
    cap_margin_v = int(play_res_y * (0.27 if is_vertical else 0.10))
    hook_font_size = max(34, int(56 * scale_factor))
    if options.layout == "vertical_split" and is_vertical:
        # Place hook banner cleanly on the seam between top facecam (720px) and bottom gameplay
        hook_margin_v = int(play_res_y * 0.345)
    else:
        hook_margin_v = int(play_res_y * (0.14 if is_vertical else 0.08))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {play_res_x}",
            f"PlayResY: {play_res_y}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Karaoke,{theme.font_name},{cap_font_size},{theme.primary_color},"
            f"{theme.active_color},{theme.outline_color},&H80000000,-1,0,0,0,100,100,0,0,"
            f"1,{theme.outline_width},{theme.shadow},2,70,70,{cap_margin_v},1",
            f"Style: HookBanner,Arial Black,{hook_font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H35000000,&H35000000,-1,0,0,0,100,100,0,0,"
            f"3,16,0,8,90,90,{hook_margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []

    if wants_hook:
        raw_hook = (candidate.hook_line or candidate.title).strip()
        wrapped_hook = "\n".join(textwrap.wrap(raw_hook, width=24)[:2])
        hook_end = min(candidate.duration_seconds, options.opening_hook_seconds)
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(hook_end)},"
            f"HookBanner,,0,0,0,,{escape_ass_text(wrapped_hook)}"
        )

    if wants_captions:
        words = extract_clip_words(transcript, candidate.start_seconds, candidate.end_seconds)
        for chunk in _group_karaoke_words(words, max_words=options.words_per_caption):
            if not chunk:
                continue
            for active_idx, active_word in enumerate(chunk):
                ev_start = active_word.start
                if active_idx + 1 < len(chunk):
                    ev_end = max(ev_start + 0.04, chunk[active_idx + 1].start)
                else:
                    ev_end = max(ev_start + 0.08, active_word.end)

                styled_tokens: list[str] = []
                for j, w in enumerate(chunk):
                    display = w.word.upper() if theme.uppercase else w.word
                    safe_word = escape_ass_text(display)
                    if j == active_idx:
                        styled_tokens.append(
                            f"{{\\c{theme.active_color}\\fscx108\\fscy108}}"
                            f"{safe_word}"
                            f"{{\\c{theme.primary_color}\\fscx100\\fscy100}}"
                        )
                    else:
                        styled_tokens.append(safe_word)

                events.append(
                    f"Dialogue: 1,{format_ass_time(ev_start)},{format_ass_time(ev_end)},"
                    f"Karaoke,,0,0,0,,{' '.join(styled_tokens)}"
                )

    if not events:
        return None
    return header + "\n" + "\n".join(events) + "\n"


def _facecam_crop_expr(position: FacecamPosition) -> str:
    """Return FFmpeg crop expression targeting common streamer facecam regions."""
    if position == "top_left":
        return "crop=iw*0.36:ih*0.42:0:0"
    if position == "mid_left":
        return "crop=iw*0.24:ih*0.26:0:ih*0.41"
    if position == "mid_right":
        return "crop=iw*0.24:ih*0.26:iw*0.76:ih*0.41"
    if position == "bottom_left":
        return "crop=iw*0.36:ih*0.42:0:ih*0.58"
    if position == "bottom_right":
        return "crop=iw*0.36:ih*0.42:iw*0.64:ih*0.58"
    # Default & `top_right` / `auto`: upper-right corner (standard IRL/gaming facecam)
    return "crop=iw*0.36:ih*0.42:iw*0.64:0"


def build_layout_filter(
    layout: LayoutMode,
    *,
    facecam_position: FacecamPosition = "top_right",
    ass_path: Path | None = None,
) -> tuple[str | None, str | None, str]:
    """Return `(filter_complex, simple_vf, map_video_label)` for FFmpeg rendering."""
    ass_clause = f"ass='{escape_ffmpeg_filter_path(ass_path)}'" if ass_path else ""

    if layout == "original":
        return None, (ass_clause or None), "[vout]"

    if layout == "vertical_crop":
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1"
        if ass_clause:
            vf = f"{vf},{ass_clause}"
        return None, vf, "[vout]"

    if layout == "vertical_blur":
        post = f",{ass_clause}" if ass_clause else ""
        # Downscale -> Gaussian blur -> upscale avoids FFmpeg boxblur yuv420p green-chroma bug
        # while rendering ~10x faster with silky smooth dimmed bokeh.
        fc = (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=270:480:force_original_aspect_ratio=increase,"
            "crop=270:480,gblur=sigma=12,"
            "scale=1080:1920:flags=bilinear,eq=brightness=-0.10:saturation=1.08,setsar=1[bg_out];"
            "[fg]scale=1080:-2:force_original_aspect_ratio=decrease,setsar=1[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2{post}[vout]"
        )
        return fc, None, "[vout]"

    if layout == "vertical_split":
        cam_crop = _facecam_crop_expr(facecam_position)
        post = f",{ass_clause}" if ass_clause else ""
        fc = (
            "[0:v]split=2[cam_src][game_src];"
            f"[cam_src]{cam_crop},scale=1080:720:force_original_aspect_ratio=increase,"
            "crop=1080:720,setsar=1[cam_out];"
            "[game_src]scale=1080:1200:force_original_aspect_ratio=increase,"
            "crop=1080:1200,setsar=1[game_out];"
            f"[cam_out][game_out]vstack=inputs=2{post}[vout]"
        )
        return fc, None, "[vout]"

    return None, (ass_clause or None), "[vout]"


def build_render_filters(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None,
    temp_dir: Path,
    clip_index: int,
) -> tuple[str | None, str | None, str, Path | None]:
    """Generate temporary `.ass` file (if enabled) and return FFmpeg filter arguments."""
    is_vertical = options.layout != "original"
    ass_script = build_ass_script(
        candidate=candidate,
        options=options,
        transcript=transcript,
        play_res_x=1080 if is_vertical else 1920,
        play_res_y=1920 if is_vertical else 1080,
    )

    ass_path: Path | None = None
    if ass_script:
        temp_dir.mkdir(parents=True, exist_ok=True)
        ass_path = temp_dir / f"clip_{clip_index:02d}_overlay.ass"
        ass_path.write_text(ass_script, encoding="utf-8")

    fc, vf, map_label = build_layout_filter(
        options.layout,
        facecam_position=options.facecam_position,
        ass_path=ass_path,
    )
    return fc, vf, map_label, ass_path
