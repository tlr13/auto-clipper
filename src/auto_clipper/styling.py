"""9:16 & 1:1 Studio layouts, karaoke ASS captions, bundled fonts, watermarks, and audio mixing."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from auto_clipper.models import (
    CaptionStyle,
    ClipCandidate,
    FacecamPosition,
    LayoutMode,
    RenderOptions,
    TextCaseMode,
    Transcript,
    WatermarkPosition,
    WordTimestamp,
)

STUDIO_FONTS: tuple[str, ...] = (
    "Montserrat",
    "Anton",
    "Poppins",
    "Outfit",
    "Inter",
    "Bebas Neue",
    "Arial Black",
    "Impact",
    "Arial",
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


@dataclass(frozen=True)
class RenderFilterPlan:
    """Complete FFmpeg filter graph & extra input specification for a single clip render."""

    extra_inputs: list[tuple[list[str], Path]] = field(default_factory=list)
    filter_complex: str | None = None
    video_filter: str | None = None
    audio_filter: str | None = None
    map_video_label: str = "[vout]"
    map_audio_label: str | None = None
    ass_path: Path | None = None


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

_WATERMARK_ASS_ALIGNMENT: dict[WatermarkPosition, int] = {
    "bottom_left": 1,
    "bottom_right": 3,
    "center": 5,
    "top_left": 7,
    "top_right": 9,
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
    return posix.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _apply_text_case(text: str, mode: TextCaseMode, *, theme_uppercase: bool) -> str:
    if mode == "uppercase":
        return text.upper()
    if mode == "title":
        return text.title()
    if mode == "original":
        return text
    return text.upper() if theme_uppercase else text


def extract_clip_words(
    transcript: Transcript | None,
    clip_start: float,
    clip_end: float,
    *,
    offset_seconds: float = 0.0,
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
                r_start = max(0.0, (w.start - clip_start) + offset_seconds)
                r_end = min(
                    clip_duration,
                    max(r_start + 0.05, (w.end - clip_start) + offset_seconds),
                )
                if r_start >= clip_duration:
                    continue
                rel_words.append(
                    WordTimestamp(start=round(r_start, 3), end=round(r_end, 3), word=cleaned)
                )
        else:
            tokens = seg.text.strip().split()
            if not tokens:
                continue
            ov_start = max(clip_start, seg.start)
            ov_end = min(clip_end, seg.end)
            span = max(0.15, ov_end - ov_start)
            per_word = span / len(tokens)
            for idx, tok in enumerate(tokens):
                r_start = max(0.0, (ov_start - clip_start) + idx * per_word + offset_seconds)
                r_end = min(clip_duration, max(r_start + 0.05, r_start + per_word))
                if r_start >= clip_duration:
                    continue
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
        if w.word.endswith((".", "!", "?", ";")):
            groups.append(bucket)
            bucket = []

    if bucket:
        groups.append(bucket)
    return groups


def _ass_alpha_color(rgb_bgr_hex: str, opacity: float) -> str:
    """Return ASS `&HAABBGGRR` color applying opacity (`0.0` transparent -> `1.0` opaque)."""
    alpha = max(0, min(255, int(round((1.0 - opacity) * 255))))
    return f"&H{alpha:02X}{rgb_bgr_hex}"


def build_ass_script(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> str | None:
    """Build a complete `.ass` subtitle, opening hook banner, and optional text watermark script."""
    wants_captions = options.caption_style != "none"
    raw_hook_base = (candidate.hook_line or candidate.title).strip()
    wants_hook = options.show_opening_hook and bool(raw_hook_base)
    wants_text_wm = (
        options.watermark_enabled
        and options.watermark_type == "text"
        and bool(options.watermark_text.strip())
    )
    if not wants_captions and not wants_hook and not wants_text_wm:
        return None

    theme = CAPTION_THEMES.get(options.caption_style, CAPTION_THEMES["hormozi"])
    is_vertical = play_res_y > play_res_x
    is_square = play_res_x == play_res_y
    scale_factor = 1.0 if is_vertical else (0.85 if is_square else 0.72)

    cap_font = options.caption_font.strip() or theme.font_name
    cap_font_size = (
        options.caption_font_size
        if options.caption_font_size is not None
        else max(32, int(theme.font_size * scale_factor))
    )
    if options.subtitle_y_percent is not None:
        # Alignment=2 anchors from bottom, so y_percent from top -> (100 - y_percent) from bottom
        cap_margin_v = max(20, int(play_res_y * ((100.0 - options.subtitle_y_percent) / 100.0)))
    else:
        cap_margin_v = int(play_res_y * (0.27 if is_vertical else (0.14 if is_square else 0.10)))

    hook_font = options.title_font.strip() or options.caption_font.strip() or "Arial Black"
    hook_font_size = (
        options.title_font_size
        if options.title_font_size is not None
        else max(34, int(56 * scale_factor))
    )
    if options.title_y_percent is not None:
        hook_margin_v = max(20, int(play_res_y * (options.title_y_percent / 100.0)))
    elif options.layout == "vertical_split" and is_vertical:
        hook_margin_v = int(play_res_y * 0.345)
    else:
        hook_margin_v = int(play_res_y * (0.14 if is_vertical else 0.08))

    wm_font = options.title_font.strip() or "Montserrat"
    wm_font_size = max(24, int((play_res_x * (options.watermark_scale_percent / 100.0)) * 0.24))
    wm_align = _WATERMARK_ASS_ALIGNMENT.get(options.watermark_position, 9)
    wm_primary = _ass_alpha_color("FFFFFF", options.watermark_opacity)
    wm_outline = _ass_alpha_color("000000", min(1.0, options.watermark_opacity * 0.9))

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
            f"Style: Karaoke,{cap_font},{cap_font_size},{theme.primary_color},"
            f"{theme.active_color},{theme.outline_color},&H80000000,-1,0,0,0,100,100,0,0,"
            f"1,{theme.outline_width},{theme.shadow},2,70,70,{cap_margin_v},1",
            f"Style: HookBanner,{hook_font},{hook_font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H35000000,&H35000000,-1,0,0,0,100,100,0,0,"
            f"3,16,0,8,90,90,{hook_margin_v},1",
            f"Style: Watermark,{wm_font},{wm_font_size},{wm_primary},{wm_primary},"
            f"{wm_outline},&HFF000000,-1,0,0,0,100,100,0,0,"
            f"1,3,1,{wm_align},48,48,48,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []

    if wants_hook:
        full_hook = f"{options.title_prefix}{raw_hook_base}{options.title_suffix}".strip()
        wrapped_hook = "\n".join(textwrap.wrap(full_hook, width=24)[:2])
        hook_end = (
            candidate.duration_seconds
            if options.hook_duration_mode == "entire"
            else min(candidate.duration_seconds, options.opening_hook_seconds)
        )
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(hook_end)},"
            f"HookBanner,,0,0,0,,{escape_ass_text(wrapped_hook)}"
        )

    if wants_text_wm:
        wm_text = escape_ass_text(options.watermark_text.strip())
        events.append(
            f"Dialogue: 3,{format_ass_time(0.0)},{format_ass_time(candidate.duration_seconds)},"
            f"Watermark,,0,0,0,,{wm_text}"
        )

    if wants_captions:
        words = extract_clip_words(
            transcript,
            candidate.start_seconds,
            candidate.end_seconds,
            offset_seconds=options.subtitle_offset_seconds,
        )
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
                    display = _apply_text_case(
                        w.word, options.text_case, theme_uppercase=theme.uppercase
                    )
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
    return "crop=iw*0.36:ih*0.42:iw*0.64:0"


def _watermark_overlay_coords(position: WatermarkPosition, margin: int = 36) -> str:
    if position == "top_left":
        return f"{margin}:{margin}"
    if position == "bottom_left":
        return f"{margin}:H-h-{margin}"
    if position == "bottom_right":
        return f"W-w-{margin}:H-h-{margin}"
    if position == "center":
        return "(W-w)/2:(H-h)/2"
    return f"W-w-{margin}:{margin}"


def _build_ass_clause(ass_path: Path | None, fonts_dir: Path | None = None) -> str:
    if ass_path is None:
        return ""
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    if fonts_dir is not None and fonts_dir.is_dir():
        escaped_fonts = escape_ffmpeg_filter_path(fonts_dir)
        return f"ass='{escaped_ass}':fontsdir='{escaped_fonts}'"
    return f"ass='{escaped_ass}'"


def _resolve_crop_x_arg(
    *,
    dynamic_crop_x_expr: str | None = None,
    crop_x_percent: float | None = None,
) -> str | None:
    if dynamic_crop_x_expr:
        return f"'{dynamic_crop_x_expr}'"
    if crop_x_percent is not None:
        ratio = max(0.0, min(1.0, crop_x_percent / 100.0))
        return f"'clip(iw*{ratio:.4f}-ow/2,0,iw-ow)'"
    return None


def _layout_dimensions(layout: LayoutMode) -> tuple[int, int]:
    if layout in {"vertical_crop", "vertical_blur", "vertical_split"}:
        return 1080, 1920
    if layout in {"square_crop", "square_blur"}:
        return 1080, 1080
    return 1920, 1080


def build_layout_filter(
    layout: LayoutMode,
    *,
    facecam_position: FacecamPosition = "top_right",
    ass_path: Path | None = None,
    fonts_dir: Path | None = None,
    dynamic_crop_x_expr: str | None = None,
    crop_x_percent: float | None = None,
    custom_facecam_crop: str | None = None,
) -> tuple[str | None, str | None, str]:
    """Return `(filter_complex, simple_vf, map_video_label)` for FFmpeg rendering."""
    ass_clause = _build_ass_clause(ass_path, fonts_dir=fonts_dir)
    crop_x = _resolve_crop_x_arg(
        dynamic_crop_x_expr=dynamic_crop_x_expr,
        crop_x_percent=crop_x_percent,
    )

    if layout == "original":
        return None, (ass_clause or None), "[vout]"

    if layout in {"vertical_crop", "square_crop"}:
        out_w, out_h = _layout_dimensions(layout)
        crop_part = f"crop={out_w}:{out_h}:{crop_x}:0" if crop_x else f"crop={out_w}:{out_h}"
        vf = (
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"{crop_part},setsar=1"
        )
        if ass_clause:
            vf = f"{vf},{ass_clause}"
        return None, vf, "[vout]"

    if layout in {"vertical_blur", "square_blur"}:
        out_w, out_h = _layout_dimensions(layout)
        blur_w, blur_h = (270, 480) if layout == "vertical_blur" else (270, 270)
        post = f",{ass_clause}" if ass_clause else ""
        fc = (
            "[0:v]split=2[bg][fg];"
            f"[bg]scale={blur_w}:{blur_h}:force_original_aspect_ratio=increase,"
            f"crop={blur_w}:{blur_h},gblur=sigma=12,"
            f"scale={out_w}:{out_h}:flags=bilinear,eq=brightness=-0.10:saturation=1.08,"
            "setsar=1[bg_out];"
            f"[fg]scale={out_w}:-2:force_original_aspect_ratio=decrease,setsar=1[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2{post}[vout]"
        )
        return fc, None, "[vout]"

    if layout == "vertical_split":
        cam_crop = custom_facecam_crop or _facecam_crop_expr(facecam_position)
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


def build_render_plan(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None,
    temp_dir: Path,
    clip_index: int,
    fonts_dir: Path | None = None,
    dynamic_crop_x_expr: str | None = None,
    custom_facecam_crop: str | None = None,
    audio_loudnorm: bool = True,
) -> RenderFilterPlan:
    """Build full video + image-watermark + BGM/Hook-SFX audio FFmpeg filter plan."""
    play_w, play_h = _layout_dimensions(options.layout)
    ass_script = build_ass_script(
        candidate=candidate,
        options=options,
        transcript=transcript,
        play_res_x=play_w,
        play_res_y=play_h,
    )

    ass_path: Path | None = None
    if ass_script:
        temp_dir.mkdir(parents=True, exist_ok=True)
        ass_path = temp_dir / f"clip_{clip_index:02d}_overlay.ass"
        ass_path.write_text(ass_script, encoding="utf-8")

    fc_video, simple_vf, map_v = build_layout_filter(
        options.layout,
        facecam_position=options.facecam_position,
        ass_path=ass_path,
        fonts_dir=fonts_dir,
        dynamic_crop_x_expr=dynamic_crop_x_expr,
        crop_x_percent=options.crop_x_percent,
        custom_facecam_crop=custom_facecam_crop,
    )

    extra_inputs: list[tuple[list[str], Path]] = []
    next_input_idx = 1

    wants_image_wm = (
        options.watermark_enabled
        and options.watermark_type == "image"
        and options.watermark_image_path is not None
        and options.watermark_image_path.is_file()
    )
    wm_idx: int | None = None
    if wants_image_wm and options.watermark_image_path is not None:
        wm_idx = next_input_idx
        extra_inputs.append(([], options.watermark_image_path))
        next_input_idx += 1

    wants_bgm = (
        options.bgm_enabled
        and options.bgm_path is not None
        and options.bgm_path.is_file()
        and options.bgm_volume > 0.0
    )
    bgm_idx: int | None = None
    if wants_bgm and options.bgm_path is not None:
        bgm_idx = next_input_idx
        bgm_pre: list[str] = ["-stream_loop", "-1"]
        if options.bgm_start_offset > 0.0:
            bgm_pre.extend(["-ss", f"{options.bgm_start_offset:.3f}"])
        extra_inputs.append((bgm_pre, options.bgm_path))
        next_input_idx += 1

    wants_sfx = (
        options.hook_sfx_enabled
        and options.hook_sfx_path is not None
        and options.hook_sfx_path.is_file()
        and options.hook_sfx_volume > 0.0
    )
    sfx_idx: int | None = None
    if wants_sfx and options.hook_sfx_path is not None:
        sfx_idx = next_input_idx
        extra_inputs.append(([], options.hook_sfx_path))
        next_input_idx += 1

    needs_audio_complex = bgm_idx is not None or sfx_idx is not None
    needs_complex = bool(fc_video) or wm_idx is not None or needs_audio_complex

    if not needs_complex:
        # Simple single-input pipeline: optionally adjust original audio volume via `-af`
        audio_parts: list[str] = []
        if abs(options.original_audio_volume - 1.0) > 0.01:
            audio_parts.append(f"volume={options.original_audio_volume:.3f}")
        if audio_loudnorm:
            audio_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        return RenderFilterPlan(
            extra_inputs=[],
            filter_complex=None,
            video_filter=simple_vf,
            audio_filter=",".join(audio_parts) if audio_parts else None,
            map_video_label=map_v,
            map_audio_label=None,
            ass_path=ass_path,
        )

    # Assemble unified filter_complex for video (+ optional image watermark) and audio mix
    fc_parts: list[str] = []
    if fc_video:
        # Strip trailing [vout] only if we need to chain an image watermark overlay
        if wm_idx is not None and fc_video.endswith("[vout]"):
            fc_parts.append(fc_video[: -len("[vout]")] + "[vbase]")
            base_v_label = "[vbase]"
        else:
            fc_parts.append(fc_video)
            base_v_label = map_v
    elif simple_vf:
        target_label = "[vbase]" if wm_idx is not None else "[vout]"
        fc_parts.append(f"[0:v]{simple_vf}{target_label}")
        base_v_label = target_label
    else:
        if wm_idx is not None:
            fc_parts.append("[0:v]null[vbase]")
            base_v_label = "[vbase]"
        else:
            fc_parts.append("[0:v]null[vout]")
            base_v_label = "[vout]"

    if wm_idx is not None:
        wm_w = max(48, int(play_w * (options.watermark_scale_percent / 100.0)))
        coords = _watermark_overlay_coords(options.watermark_position)
        fc_parts.append(
            f"[{wm_idx}:v]format=rgba,scale={wm_w}:-1,"
            f"colorchannelmixer=aa={options.watermark_opacity:.2f}[wm_img];"
            f"{base_v_label}[wm_img]overlay={coords}:format=auto[vout]"
        )

    map_audio_label: str | None = "0:a?"
    if needs_audio_complex:
        dur = max(0.2, candidate.duration_seconds)
        mix_labels: list[str] = ["[a_orig]"]
        fc_parts.append(f"[0:a]volume={options.original_audio_volume:.3f}[a_orig]")

        if bgm_idx is not None:
            fc_parts.append(
                f"[{bgm_idx}:a]atrim=duration={dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.bgm_volume:.3f}[a_bgm]"
            )
            mix_labels.append("[a_bgm]")

        if sfx_idx is not None:
            fc_parts.append(
                f"[{sfx_idx}:a]atrim=duration={min(dur, 6.0):.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.hook_sfx_volume:.3f}[a_sfx]"
            )
            mix_labels.append("[a_sfx]")

        loudnorm_tail = ",loudnorm=I=-14:TP=-1.5:LRA=11" if audio_loudnorm else ""
        fc_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
            f"duration=first:dropout_transition=2:normalize=0{loudnorm_tail}[aout]"
        )
        map_audio_label = "[aout]"
        audio_filter_out = None
    else:
        audio_parts_complex: list[str] = []
        if abs(options.original_audio_volume - 1.0) > 0.01:
            audio_parts_complex.append(f"volume={options.original_audio_volume:.3f}")
        if audio_loudnorm:
            audio_parts_complex.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        audio_filter_out = ",".join(audio_parts_complex) if audio_parts_complex else None

    return RenderFilterPlan(
        extra_inputs=extra_inputs,
        filter_complex=";".join(fc_parts),
        video_filter=None,
        audio_filter=audio_filter_out,
        map_video_label="[vout]",
        map_audio_label=map_audio_label,
        ass_path=ass_path,
    )


def build_render_filters(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None,
    temp_dir: Path,
    clip_index: int,
    fonts_dir: Path | None = None,
    dynamic_crop_x_expr: str | None = None,
    custom_facecam_crop: str | None = None,
) -> tuple[str | None, str | None, str, Path | None]:
    """Backwards-compatible helper returning `(filter_complex, simple_vf, map_label, ass_path)`."""
    plan = build_render_plan(
        candidate=candidate,
        options=options,
        transcript=transcript,
        temp_dir=temp_dir,
        clip_index=clip_index,
        fonts_dir=fonts_dir,
        dynamic_crop_x_expr=dynamic_crop_x_expr,
        custom_facecam_crop=custom_facecam_crop,
    )
    return plan.filter_complex, plan.video_filter, plan.map_video_label, plan.ass_path
