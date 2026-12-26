"""9:16 & 1:1 Studio layouts, karaoke ASS captions, bundled fonts, watermarks, and audio mixing."""

from __future__ import annotations

import os
import re
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from auto_clipper.models import (
    CaptionStyle,
    ClipCandidate,
    FacecamPosition,
    HookBannerStyle,
    LayoutMode,
    RenderOptions,
    TextCaseMode,
    Transcript,
    WatermarkPosition,
    WordTimestamp,
)
from auto_clipper.pacing import (
    KeepSegment,
    build_audio_edge_fade_clause,
    build_tight_cut_filter_parts,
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
    border_style: int = 1
    back_color: str = "&H80000000"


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
    hook_banner_path: Path | None = None
    source_badge_path: Path | None = None
    output_duration_seconds: float | None = None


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
    "youtube_yellow": CaptionTheme(
        font_name="Anton",
        font_size=80,
        primary_color="&H00FFFFFF",
        active_color="&H0000E8FF",  # crisp YouTube yellow
        outline_color="&H00000000",
        outline_width=7,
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
    "box_red": CaptionTheme(
        font_name="Montserrat",
        font_size=70,
        primary_color="&H00FFFFFF",
        active_color="&H0000FFFF",
        outline_color="&H001818E0",  # vivid red box (BGR)
        outline_width=12,
        shadow=0,
        uppercase=True,
        border_style=3,
        back_color="&H001818E0",
    ),
    "box_yellow": CaptionTheme(
        font_name="Montserrat",
        font_size=70,
        primary_color="&H00101010",
        active_color="&H001818E0",
        outline_color="&H0000E8FF",  # bright yellow box (BGR)
        outline_width=12,
        shadow=0,
        uppercase=True,
        border_style=3,
        back_color="&H0000E8FF",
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
    "minimal_white": CaptionTheme(
        font_name="Inter",
        font_size=60,
        primary_color="&H00FFFFFF",
        active_color="&H00FFFFFF",
        outline_color="&H00000000",
        outline_width=3,
        shadow=2,
        uppercase=False,
    ),
    "editorial_warm": CaptionTheme(
        font_name="Poppins",
        font_size=64,
        primary_color="&H00EAEFF5",
        active_color="&H0080C8FF",  # warm amber highlight
        outline_color="&H00141418",
        outline_width=4,
        shadow=2,
        uppercase=False,
    ),
    "arcade_retro": CaptionTheme(
        font_name="Bebas Neue",
        font_size=84,
        primary_color="&H00F0FFE0",
        active_color="&H00FF38B8",  # neon magenta highlight
        outline_color="&H00180028",
        outline_width=6,
        shadow=4,
        uppercase=True,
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


_SPEAKER_NOISE_RE = re.compile(r"^>+$")
_CJK_SCRIPT_RE = re.compile(r"[\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
_LATIN_ONLY_FONTS = frozenset(
    {
        "montserrat",
        "anton",
        "poppins",
        "outfit",
        "inter",
        "bebas neue",
        "arial black",
        "impact",
        "arial",
    }
)


def _contains_cjk(text: str) -> bool:
    return bool(text and _CJK_SCRIPT_RE.search(text))


def _resolve_cjk_safe_font(preferred_font: str) -> str:
    """Switch Latin-only fonts to a native OS CJK font so Chinese/Japanese/Korean render cleanly."""
    if preferred_font.strip().lower() not in _LATIN_ONLY_FONTS:
        return preferred_font
    if os.name == "nt":
        return "Microsoft YaHei"
    if sys.platform == "darwin":
        return "PingFang SC"
    return "Noto Sans CJK SC"


def _tokenize_segment_text(text: str) -> list[str]:
    """Tokenize segment text into words, splitting long unspaced CJK phrases cleanly."""
    raw_tokens = text.strip().split()
    tokens: list[str] = []
    for tok in raw_tokens:
        if _contains_cjk(tok) and len(tok) > 10:
            # Split long unspaced CJK phrases into readable 6-8 char chunks
            for i in range(0, len(tok), 7):
                piece = tok[i : i + 7].strip()
                if piece:
                    tokens.append(piece)
        else:
            tokens.append(tok)
    return tokens


def _strip_stage_directions(words: list[WordTimestamp]) -> list[WordTimestamp]:
    """Remove bracketed non-speech stage cues (e.g. `[In Mandarin]`, `[Music]`) and `>>`."""
    cleaned: list[WordTimestamp] = []
    in_bracket = False
    for w in words:
        tok = w.word.strip()
        if not tok or _SPEAKER_NOISE_RE.match(tok):
            continue
        if in_bracket:
            if "]" in tok:
                in_bracket = False
                remainder = tok.split("]", 1)[1].strip()
                if remainder:
                    cleaned.append(w.model_copy(update={"word": remainder}))
            continue
        if tok.startswith("["):
            if "]" in tok:
                remainder = tok.split("]", 1)[1].strip()
                if remainder:
                    cleaned.append(w.model_copy(update={"word": remainder}))
            else:
                in_bracket = True
            continue
        # Strip inline bracketed fragments if attached to a word
        stripped = re.sub(r"\[[^\]]*\]", "", tok).strip()
        if stripped and not _SPEAKER_NOISE_RE.match(stripped):
            cleaned.append(w.model_copy(update={"word": stripped}))
    return cleaned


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
            tokens = _tokenize_segment_text(seg.text)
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

    return _strip_stage_directions(rel_words)


_FONT_WIDTH_MULTIPLIERS: dict[str, float] = {
    "bebas neue": 0.62,
    "anton": 0.72,
    "impact": 0.76,
    "arial": 1.02,
    "poppins": 1.04,
    "inter": 1.05,
    "outfit": 1.06,
    "microsoft yahei": 1.05,
    "pingfang sc": 1.05,
    "noto sans cjk sc": 1.05,
    "arial black": 1.15,
    "montserrat": 1.16,
}


def _estimate_line_width_px(
    text: str,
    *,
    font_name: str,
    font_size: int,
    outline_width: int = 0,
    active_scale: float = 1.0,
) -> float:
    """Conservatively estimate rendered ASS line width in pixels for bold stroked fonts."""
    if not text:
        return 0.0
    units = 0.0
    for ch in text:
        if ch == " ":
            units += 0.30
        elif _contains_cjk(ch):
            units += 1.02
        elif ch in "iIl1|!.,;:'\"`":
            units += 0.34
        elif ch in "fjtJr()-/\\[]{}":
            units += 0.45
        elif ch in "MWQO@#%&":
            units += 0.88
        elif ch.isupper():
            units += 0.68
        elif ch in "mw":
            units += 0.78
        else:
            units += 0.56
    font_mult = _FONT_WIDTH_MULTIPLIERS.get(font_name.strip().lower(), 1.06)
    # Calibrated against libass ascender+descender Fontsize scaling (+~14% safety margin)
    return (units * font_mult * font_size * active_scale * 0.64) + (outline_width * 2.5)


def _fit_font_size_to_width(
    lines: list[str],
    *,
    font_name: str,
    base_font_size: int,
    max_width_px: float,
    outline_width: int = 0,
    active_scale: float = 1.0,
    min_font_size: int = 26,
) -> int:
    """Return a font size `<= base_font_size` that fits the widest line in `max_width_px`."""
    if not lines or max_width_px <= 0:
        return base_font_size
    widest = max(
        _estimate_line_width_px(
            line,
            font_name=font_name,
            font_size=base_font_size,
            outline_width=outline_width,
            active_scale=active_scale,
        )
        for line in lines
    )
    if widest <= max_width_px:
        return base_font_size
    ratio = max_width_px / max(1.0, widest)
    return max(min_font_size, int(base_font_size * ratio))


def _group_karaoke_words(
    words: list[WordTimestamp],
    *,
    max_words: int = 3,
    max_gap_seconds: float = 0.65,
    min_chunk_seconds: float = 0.35,
    max_line_width_px: float | None = None,
    measure_text_fn: Callable[[str], float] | None = None,
) -> list[list[WordTimestamp]]:
    """Group words into natural caption lines with anti-flash protection & pixel width guard.

    Adopted from `video-use`: avoids subliminal < 0.35s caption flashes by allowing a fast
    multi-word cue to absorb 1 extra word (within `max_line_width_px`) when there is no pause
    or sentence punctuation.
    """
    groups: list[list[WordTimestamp]] = []
    bucket: list[WordTimestamp] = []
    limit = max(1, max_words)

    for w in words:
        if bucket:
            gap = w.start - bucket[-1].end
            bucket_dur = bucket[-1].end - bucket[0].start
            exceeds_width = False
            if max_line_width_px is not None and measure_text_fn is not None:
                candidate_text = " ".join([*(b.word for b in bucket), w.word])
                exceeds_width = measure_text_fn(candidate_text) > max_line_width_px

            # Anti-flash: if cue is < min_chunk_seconds and tightly spoken, allow +1 word
            can_absorb_flash = (
                bucket_dur < min_chunk_seconds
                and gap <= 0.30
                and len(bucket) < limit + 1
                and not exceeds_width
            )
            hit_word_cap = len(bucket) >= limit and not can_absorb_flash
            if hit_word_cap or gap > max_gap_seconds or exceeds_width:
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


_RGBA = tuple[int, int, int, int]
_PILL_BANNER_PALETTES: dict[str, tuple[_RGBA, _RGBA, _RGBA]] = {
    "white_pill": ((255, 255, 255, 255), (12, 12, 14, 255), (0, 0, 0, 62)),
    "yellow_pill": ((255, 232, 0, 255), (12, 12, 14, 255), (0, 0, 0, 72)),
    "black_pill": ((14, 14, 18, 240), (255, 255, 255, 255), (0, 0, 0, 76)),
    "red_gradient": ((224, 30, 34, 255), (255, 255, 255, 255), (0, 0, 0, 88)),
}


def _uses_pill_banner(options: RenderOptions) -> bool:
    """Return True when the Opening Hook Banner uses the rounded Pillow PNG pill renderer."""
    return options.show_opening_hook and options.hook_banner_style in _PILL_BANNER_PALETTES


def _resolve_raw_hook_text(candidate: ClipCandidate, options: RenderOptions) -> str:
    """Return raw opening hook text (title or hook_line) with prefix/suffix and case applied."""
    if options.hook_text_source == "hook_line":
        raw_base = (candidate.hook_line or candidate.title).strip()
    else:
        raw_base = (candidate.title or candidate.hook_line).strip()
    if not raw_base:
        return ""
    full_hook = f"{options.title_prefix}{raw_base}{options.title_suffix}".strip()
    if options.hook_banner_style in _PILL_BANNER_PALETTES:
        # Native Reels/TikTok rounded pill preserves natural sentence casing under "theme"
        return _apply_text_case(full_hook, options.text_case, theme_uppercase=False)
    return full_hook


def _load_pil_font(
    font_name: str,
    font_size: int,
    *,
    fonts_dir: Path | None = None,
    needs_cjk: bool = False,
):
    """Load a bold/clean TrueType font for Pillow pill banners with CJK & OS fallbacks."""
    from PIL import ImageFont

    candidates: list[Path] = []
    if needs_cjk:
        if os.name == "nt":
            win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            candidates.extend(
                [
                    win_fonts / "msyhbd.ttc",
                    win_fonts / "msyh.ttc",
                    win_fonts / "simhei.ttf",
                ]
            )
        elif sys.platform == "darwin":
            candidates.extend(
                [
                    Path("/System/Library/Fonts/PingFang.ttc"),
                    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                ]
            )
        else:
            candidates.extend(
                [
                    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
                    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
                    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                ]
            )

    requested = font_name.strip().lower()
    if fonts_dir is not None and fonts_dir.is_dir():
        for ext in ("*.ttf", "*.otf"):
            for font_file in sorted(fonts_dir.glob(ext)):
                if font_file.stem.lower() == requested:
                    candidates.append(font_file)
        # Prefer bundled Inter Bold / Poppins Bold as clean geometric fallbacks
        for fallback_name in ("Inter.ttf", "Poppins.ttf", "Montserrat.ttf", "Anton.ttf"):
            fb_path = fonts_dir / fallback_name
            if fb_path.is_file() and fb_path not in candidates:
                candidates.append(fb_path)

    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates.extend(
            [
                win_fonts / "arialbd.ttf",
                win_fonts / "segoeuib.ttf",
                win_fonts / "arial.ttf",
            ]
        )
    elif sys.platform == "darwin":
        candidates.extend(
            [
                Path("/System/Library/Fonts/HelveticaNeue.ttc"),
                Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            ]
        )

    for path in candidates:
        if not path.is_file():
            continue
        try:
            loaded = ImageFont.truetype(str(path), font_size)
            # Variable fonts (e.g. Montserrat.ttf / Outfit.ttf) default to Thin; switch to Bold
            try:
                loaded.set_variation_by_name("Bold")
            except Exception:
                try:
                    loaded.set_variation_by_axes([700])
                except Exception:
                    pass
            return loaded
        except OSError:
            continue

    return ImageFont.load_default()


def _measure_pil_text_width(font, text: str) -> float:
    if not text:
        return 0.0
    bbox = font.getbbox(text)
    return float(max(0, bbox[2] - bbox[0]))


def _wrap_pil_balanced_lines(
    text: str,
    font,
    *,
    max_width_px: float,
    max_lines: int = 3,
) -> list[str]:
    """Wrap text into 1..`max_lines` visually balanced lines measured with actual font metrics."""
    words = text.split()
    if not words:
        return []
    if len(words) == 1 or _measure_pil_text_width(font, text) <= max_width_px:
        return [" ".join(words)]

    # Optimal 2-line balanced split if it fits cleanly within max_width_px
    best_two: tuple[float, list[str]] | None = None
    for split_idx in range(1, len(words)):
        l1 = " ".join(words[:split_idx])
        l2 = " ".join(words[split_idx:])
        w1 = _measure_pil_text_width(font, l1)
        w2 = _measure_pil_text_width(font, l2)
        if w1 <= max_width_px and w2 <= max_width_px:
            # Prefer visually balanced widths with line 1 equal or slightly wider than line 2
            imbalance = abs(w1 - w2) + (18.0 if w2 > w1 + 24.0 else 0.0)
            score = max(w1, w2) * 0.35 + imbalance
            if best_two is None or score < best_two[0]:
                best_two = (score, [l1, l2])
    if best_two is not None:
        return best_two[1]

    # Greedy pixel-measured wrap up to max_lines
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join([*current, word]) if current else word
        if current and _measure_pil_text_width(font, trial) > max_width_px:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))

    if len(lines) <= max_lines:
        return lines

    # Truncate cleanly onto `max_lines` with ellipsis if extremely long
    kept = lines[: max_lines - 1]
    tail_words = " ".join(lines[max_lines - 1 :]).split()
    tail_line = ""
    for w in tail_words:
        cand = f"{tail_line} {w}".strip()
        if _measure_pil_text_width(font, f"{cand}...") <= max_width_px:
            tail_line = cand
        else:
            break
    kept.append(f"{tail_line}..." if tail_line else f"{tail_words[0][:16]}...")
    return kept


def render_pill_hook_banner_png(
    *,
    text: str,
    style: HookBannerStyle,
    output_path: Path,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    font_name: str = "Inter",
    font_size: int | None = None,
    fonts_dir: Path | None = None,
    max_lines: int = 2,
) -> tuple[Path, int, int]:
    """Render an Instagram/TikTok-style rounded connected per-line pill title banner PNG.

    Returns `(png_path, banner_width_px, banner_height_px)` rendered with 2x supersampling
    for razor-sharp anti-aliased rounded corners, inner concave fillets, and soft shadow.
    """
    from PIL import Image, ImageDraw, ImageFilter

    bg_rgba, fg_rgba, shadow_rgba = _PILL_BANNER_PALETTES.get(
        style,
        _PILL_BANNER_PALETTES["white_pill"],
    )

    is_vertical = play_res_y > play_res_x
    is_square = play_res_x == play_res_y
    scale_factor = 1.0 if is_vertical else (0.88 if is_square else 0.78)
    base_fs = font_size if font_size is not None else max(38, int(round(68 * scale_factor)))
    needs_cjk = _contains_cjk(text)

    margin_lr = int(round(play_res_x * (0.072 if is_vertical else 0.09)))
    max_banner_w = max(240, play_res_x - 2 * margin_lr)

    # Pick font size & balanced lines so widest pill stays cleanly within `max_banner_w`
    chosen_fs = base_fs
    chosen_lines: list[str] = []
    chosen_font = None
    for fs_try in range(base_fs, 27, -2):
        pad_x_try = int(round(fs_try * 0.56))
        max_text_w = max(160.0, max_banner_w - 2 * pad_x_try)
        pil_font = _load_pil_font(font_name, fs_try, fonts_dir=fonts_dir, needs_cjk=needs_cjk)
        lines = _wrap_pil_balanced_lines(
            text,
            pil_font,
            max_width_px=max_text_w,
            max_lines=max_lines,
        )
        widest_line = max((_measure_pil_text_width(pil_font, ln) for ln in lines), default=0.0)
        chosen_fs = fs_try
        chosen_lines = lines
        chosen_font = pil_font
        if widest_line <= max_text_w:
            break

    assert chosen_font is not None and chosen_lines

    # Supersample 2x for buttery smooth anti-aliased pill arcs & concave junctions
    ss = 2
    hi_font = _load_pil_font(
        font_name,
        chosen_fs * ss,
        fonts_dir=fonts_dir,
        needs_cjk=needs_cjk,
    )
    pad_x = int(round(chosen_fs * 0.56 * ss))
    pad_y = int(round(chosen_fs * 0.25 * ss))
    radius = int(round(chosen_fs * 0.34 * ss))
    shadow_pad = 18 * ss

    ref_bbox = hi_font.getbbox("Agypq|")
    ref_top = ref_bbox[1]
    ref_h = max(16, ref_bbox[3] - ref_bbox[1])
    pill_h = ref_h + 2 * pad_y
    overlap_y = max(4, int(round(pad_y * 0.45)))
    line_step = pill_h - overlap_y

    text_widths = [_measure_pil_text_width(hi_font, ln) for ln in chosen_lines]
    pill_widths = [int(round(tw + 2 * pad_x)) for tw in text_widths]

    # Snap nearly-equal adjacent pill widths so tiny 4-15px notches never look jagged
    min_step_diff = int(round(radius * 2.15))
    for _ in range(2):
        for i in range(len(pill_widths) - 1):
            diff = abs(pill_widths[i] - pill_widths[i + 1])
            if 0 < diff < min_step_diff:
                target_w = max(pill_widths[i], pill_widths[i + 1])
                pill_widths[i] = target_w
                pill_widths[i + 1] = target_w

    max_pill_w = max(pill_widths)
    total_pills_h = pill_h + (len(chosen_lines) - 1) * line_step
    canvas_w = max_pill_w + 2 * shadow_pad
    canvas_h = total_pills_h + 2 * shadow_pad
    cx = canvas_w / 2.0

    # Build crisp monochrome pill union mask + inner concave corner fillets
    mask = Image.new("L", (canvas_w, canvas_h), 0)
    mdraw = ImageDraw.Draw(mask)

    boxes: list[tuple[int, int, int, int]] = []
    for idx, pw in enumerate(pill_widths):
        x0 = int(round(cx - pw / 2.0))
        x1 = x0 + pw
        y0 = shadow_pad + idx * line_step
        y1 = y0 + pill_h
        boxes.append((x0, y0, x1, y1))
        mdraw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=255)

    # Carve smooth Instagram/TikTok concave inner fillets where adjacent pills step inward/outward
    for idx in range(len(boxes) - 1):
        ux0, uy0, ux1, uy1 = boxes[idx]
        lx0, ly0, lx1, ly1 = boxes[idx + 1]
        if ux0 < lx0:
            # Square off the hidden upper corners of the narrower lower pill so its vertical walls
            # meet the upper pill's flat bottom edge cleanly with zero inward notch.
            bridge_bottom = min(ly1 - radius, ly0 + radius)
            if bridge_bottom > ly0:
                mdraw.rectangle([lx0, ly0, lx1, bridge_bottom], fill=255)
            dx = lx0 - ux0
            fr = int(min(radius * 0.75, max(0, dx - radius - 2), (ly1 - uy1 - radius) * 0.85))
            if fr >= 4:
                # Left concave junction below upper bar & left of lower bar
                mdraw.rectangle([lx0 - fr, uy1 - 2, lx0 + 2, uy1 + fr], fill=255)
                mdraw.ellipse([lx0 - 2 * fr, uy1, lx0, uy1 + 2 * fr], fill=0)
                # Right concave junction below upper bar & right of lower bar
                mdraw.rectangle([lx1 - 2, uy1 - 2, lx1 + fr, uy1 + fr], fill=255)
                mdraw.ellipse([lx1, uy1, lx1 + 2 * fr, uy1 + 2 * fr], fill=0)
        elif lx0 < ux0:
            # Square off the hidden lower corners of the narrower upper pill so its vertical walls
            # meet the lower pill's flat top edge cleanly with zero inward notch.
            bridge_top = max(uy0 + radius, uy1 - radius)
            if bridge_top < uy1:
                mdraw.rectangle([ux0, bridge_top, ux1, uy1], fill=255)
            dx = ux0 - lx0
            fr = int(min(radius * 0.75, max(0, dx - radius - 2), (ly0 - uy0 - radius) * 0.85))
            if fr >= 4:
                # Left concave junction above lower bar & left of upper bar
                mdraw.rectangle([ux0 - fr, ly0 - fr, ux0 + 2, ly0 + 2], fill=255)
                mdraw.ellipse([ux0 - 2 * fr, ly0 - 2 * fr, ux0, ly0], fill=0)
                # Right concave junction above lower bar & right of upper bar
                mdraw.rectangle([ux1 - 2, ly0 - fr, ux1 + fr, ly0 + 2], fill=255)
                mdraw.ellipse([ux1, ly0 - 2 * fr, ux1 + 2 * fr, ly0], fill=0)
        else:
            # Identical widths: fuse the shared seam into straight vertical edges
            seam_top = max(uy0 + radius, uy1 - radius)
            seam_bottom = min(ly1 - radius, ly0 + radius)
            if seam_bottom > seam_top:
                mdraw.rectangle([ux0, seam_top, ux1, seam_bottom], fill=255)

    # Compose soft drop shadow -> crisp pill body -> razor-sharp text
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    if shadow_rgba[3] > 0:
        shadow_alpha = mask.point(lambda p: int(p * shadow_rgba[3] / 255))
        shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        shadow_fill = Image.new("RGBA", (canvas_w, canvas_h), (*shadow_rgba[:3], 255))
        shadow_layer.paste(shadow_fill, (0, 4 * ss), shadow_alpha)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=7 * ss))
        img = Image.alpha_composite(img, shadow_layer)

    pill_alpha = mask.point(lambda p: int(p * bg_rgba[3] / 255))
    pill_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    if style == "red_gradient":
        # Classic Red Pro: smooth vertical red gradient fill + subtle top highlight rim
        grad = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(grad)
        top_c = (232, 34, 34)
        bot_c = (148, 10, 14)
        for y in range(canvas_h):
            t_r = y / max(1, canvas_h - 1)
            r = int(round(top_c[0] + (bot_c[0] - top_c[0]) * t_r))
            g = int(round(top_c[1] + (bot_c[1] - top_c[1]) * t_r))
            b = int(round(top_c[2] + (bot_c[2] - top_c[2]) * t_r))
            gdraw.line([(0, y), (canvas_w, y)], fill=(r, g, b, 255))
        pill_layer.paste(grad, (0, 0), pill_alpha)
        img = Image.alpha_composite(img, pill_layer)
        # Subtle specular top rim ONLY along the very top pill edge (keeps fused seam seamless)
        rim = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rim)
        top_bx0, top_by0, top_bx1, _top_by1 = boxes[0]
        rdraw.line(
            [(top_bx0 + radius, top_by0 + ss), (top_bx1 - radius, top_by0 + ss)],
            fill=(255, 135, 135, 120),
            width=max(1, ss),
        )
        img = Image.alpha_composite(img, rim)
    else:
        pill_fill = Image.new("RGBA", (canvas_w, canvas_h), (*bg_rgba[:3], 255))
        pill_layer.paste(pill_fill, (0, 0), pill_alpha)
        img = Image.alpha_composite(img, pill_layer)

    tdraw = ImageDraw.Draw(img)
    for idx, line in enumerate(chosen_lines):
        _x0, y0, _x1, _y1 = boxes[idx]
        lbbox = hi_font.getbbox(line)
        lw = lbbox[2] - lbbox[0]
        tx = int(round(cx - lw / 2.0 - lbbox[0]))
        ty = int(round(y0 + pad_y - ref_top))
        tdraw.text((tx, ty), line, font=hi_font, fill=fg_rgba)

    out_w = max(2, canvas_w // ss)
    out_h = max(2, canvas_h // ss)
    final_img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(output_path, format="PNG")
    return output_path, out_w, out_h


def render_source_badge_png(
    channel_name: str,
    output_path: Path,
    *,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    fonts_dir: Path | None = None,
) -> tuple[Path, int, int]:
    """Render a frosted dark creator attribution pill (`▶ CHANNEL NAME`) with 2x supersampling."""
    from PIL import Image, ImageDraw

    label = channel_name.strip().upper()[:28]
    ss = 2
    scale_f = 1.0 if play_res_y > play_res_x else 0.85
    fs = max(22, int(round(26 * scale_f)))
    hi_font = _load_pil_font("Inter", fs * ss, fonts_dir=fonts_dir, needs_cjk=_contains_cjk(label))

    pad_x = 18 * ss
    pad_y = 10 * ss
    icon_w = int(round(32 * scale_f * ss))
    icon_h = int(round(22 * scale_f * ss))
    gap = 12 * ss
    lbbox = hi_font.getbbox(label)
    tw = max(1, lbbox[2] - lbbox[0])
    th = max(1, lbbox[3] - lbbox[1])

    canvas_h = max(icon_h, th) + 2 * pad_y
    canvas_w = pad_x + icon_w + gap + tw + pad_x
    rad = canvas_h // 2

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, canvas_w - 1, canvas_h - 1],
        radius=rad,
        fill=(14, 14, 18, 192),
        outline=(255, 255, 255, 55),
        width=max(1, ss),
    )
    # YouTube-style rounded red play badge + crisp white triangle
    ix0 = pad_x
    iy0 = (canvas_h - icon_h) // 2
    draw.rounded_rectangle(
        [ix0, iy0, ix0 + icon_w, iy0 + icon_h],
        radius=max(4, 6 * ss),
        fill=(230, 33, 23, 255),
    )
    tri_cx = ix0 + icon_w // 2
    tri_cy = iy0 + icon_h // 2
    tri_h = int(icon_h * 0.48)
    tri_w = int(tri_h * 0.92)
    draw.polygon(
        [
            (tri_cx - tri_w // 2 + ss, tri_cy - tri_h // 2),
            (tri_cx - tri_w // 2 + ss, tri_cy + tri_h // 2),
            (tri_cx + tri_w // 2 + ss, tri_cy),
        ],
        fill=(255, 255, 255, 255),
    )
    tx = ix0 + icon_w + gap - lbbox[0]
    ty = (canvas_h - th) // 2 - lbbox[1]
    draw.text((tx, ty), label, font=hi_font, fill=(255, 255, 255, 245))

    out_w = max(2, canvas_w // ss)
    out_h = max(2, canvas_h // ss)
    final_img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(output_path, format="PNG")
    return output_path, out_w, out_h


def _format_hook_banner_text(
    candidate: ClipCandidate,
    options: RenderOptions,
    *,
    theme_uppercase: bool,
    max_chars_per_line: int | None = None,
) -> str:
    """Resolve and format crisp, mobile-legible text for the Opening Hook Banner."""
    if options.hook_text_source == "hook_line":
        raw_base = (candidate.hook_line or candidate.title).strip()
    else:
        raw_base = (candidate.title or candidate.hook_line).strip()
    if not raw_base:
        return ""

    full_hook = f"{options.title_prefix}{raw_base}{options.title_suffix}".strip()
    if options.hook_text_source == "title":
        # Punchy 2-line viral title banner (uppercase by default for instant scroll legibility)
        formatted = _apply_text_case(
            full_hook,
            options.text_case,
            theme_uppercase=True if options.text_case == "theme" else theme_uppercase,
        )
        max_width = max(10, min(18, max_chars_per_line)) if max_chars_per_line else 18
        max_lines = 2
        max_chars = max(24, max_width * max_lines + 4)
    else:
        formatted = full_hook
        max_width = max(14, min(24, max_chars_per_line)) if max_chars_per_line else 24
        max_lines = 3
        max_chars = max(36, max_width * max_lines)

    wrapped_lines = textwrap.wrap(formatted, width=max_width, break_long_words=False)
    if len(wrapped_lines) > max_lines:
        shortened = textwrap.shorten(formatted, width=max_chars, placeholder="...")
        wrapped_lines = textwrap.wrap(shortened, width=max_width, break_long_words=False)[
            :max_lines
        ]
    return "\n".join(wrapped_lines)


def _sanitize_ffmpeg_color(raw: str, default: str = "0xF22914") -> str:
    """Validate and normalize a hex color (`#RRGGBB` or `0xRRGGBB`) for FFmpeg `color=`."""
    cleaned = raw.strip()
    if cleaned.startswith("#") and len(cleaned) == 7:
        cleaned = "0x" + cleaned[1:]
    if re.fullmatch(r"0x[0-9A-Fa-f]{6}", cleaned):
        return cleaned
    return default


def _build_narrator_intro_events(
    text: str,
    duration: float,
    *,
    font_name: str,
    font_size: int,
    safe_width_px: float,
) -> list[str]:
    """Split narrator commentary into readable 2-line chunks paced across `[0, duration]`."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or duration <= 0.15:
        return []
    words = cleaned.split()
    chunk_size = 5 if len(words) > 7 else len(words)
    chunks: list[str] = [
        " ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)
    ]
    total_chars = max(1, sum(len(c) for c in chunks))
    events: list[str] = []
    cursor = 0.0
    for idx, chunk_text in enumerate(chunks):
        share = (len(chunk_text) / total_chars) * duration
        ev_start = cursor
        ev_end = duration if idx == len(chunks) - 1 else min(duration, cursor + max(0.4, share))
        cursor = ev_end
        wrapped_lines = textwrap.wrap(chunk_text, width=26, break_long_words=False)[:2]
        fitted_fs = _fit_font_size_to_width(
            wrapped_lines,
            font_name=font_name,
            base_font_size=font_size,
            max_width_px=safe_width_px,
            outline_width=14,
            min_font_size=26,
        )
        fs_tag = f"{{\\fs{fitted_fs}}}" if fitted_fs < font_size else ""
        payload = escape_ass_text("\n".join(wrapped_lines))
        events.append(
            f"Dialogue: 2,{format_ass_time(ev_start)},{format_ass_time(ev_end)},"
            f"NarratorIntro,,0,0,0,,{fs_tag}{payload}"
        )
    return events


def build_ass_script(
    *,
    candidate: ClipCandidate,
    options: RenderOptions,
    transcript: Transcript | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    time_shift_seconds: float = 0.0,
    intro_commentary_text: str = "",
    intro_commentary_duration: float = 0.0,
    editorial_badge_text: str = "",
    total_duration_seconds: float | None = None,
) -> str | None:
    """Build a complete `.ass` subtitle, opening hook, editorial commentary, & watermark script."""
    wants_captions = options.caption_style != "none"
    theme = CAPTION_THEMES.get(options.caption_style, CAPTION_THEMES["hormozi"])
    is_vertical = play_res_y > play_res_x
    is_square = play_res_x == play_res_y
    scale_factor = 1.0 if is_vertical else (0.85 if is_square else 0.72)

    hook_font = options.title_font.strip() or options.caption_font.strip() or "Anton"
    default_hook_px = 74 if options.hook_text_source == "title" else 60
    hook_font_size = (
        options.title_font_size
        if options.title_font_size is not None
        else max(40, int(default_hook_px * scale_factor))
    )
    hook_margin_lr = 72
    hook_box_outline = 18
    safe_hook_width = max(200.0, play_res_x - (2 * hook_margin_lr) - (2 * hook_box_outline))
    avg_hook_char_px = max(
        10.0,
        _estimate_line_width_px("A" * 10, font_name=hook_font, font_size=hook_font_size) / 10.0,
    )
    hook_max_chars = max(10, int(safe_hook_width // avg_hook_char_px))

    uses_pill_banner = _uses_pill_banner(options)
    wrapped_hook = (
        _format_hook_banner_text(
            candidate,
            options,
            theme_uppercase=theme.uppercase,
            max_chars_per_line=hook_max_chars,
        )
        if (options.show_opening_hook and not uses_pill_banner)
        else ""
    )
    wants_hook = options.show_opening_hook and (not uses_pill_banner) and bool(wrapped_hook)
    wants_text_wm = (
        options.watermark_enabled
        and options.watermark_type == "text"
        and bool(options.watermark_text.strip())
    )
    wants_intro_commentary = bool(intro_commentary_text.strip()) and intro_commentary_duration > 0.1
    resolved_badge = (
        editorial_badge_text.strip()
        or options.editorial_badge_text.strip()
        or (
            candidate.editorial_commentary.context_badge.strip()
            if candidate.editorial_commentary is not None
            else ""
        )
        or ("EDITORIAL BREAKDOWN" if options.show_editorial_badge else "")
    )
    wants_badge = options.show_editorial_badge and bool(resolved_badge)

    if (
        not wants_captions
        and not wants_hook
        and not wants_text_wm
        and not wants_intro_commentary
        and not wants_badge
    ):
        return None

    cap_font = options.caption_font.strip() or theme.font_name
    cjk_target = options.subtitle_target_language in {"ja", "ko", "zh"}
    if wants_captions and transcript is not None:
        clip_text_sample = "".join(
            seg.text
            for seg in transcript.segments
            if seg.end > candidate.start_seconds and seg.start < candidate.end_seconds
        )
        if (options.subtitle_translation != "translate_en" and _contains_cjk(clip_text_sample)) or (
            options.subtitle_translation == "translate_en" and cjk_target
        ):
            cap_font = _resolve_cjk_safe_font(cap_font)
    cap_font_size = (
        options.caption_font_size
        if options.caption_font_size is not None
        else max(32, int(theme.font_size * scale_factor))
    )
    if options.subtitle_y_percent is not None:
        # Alignment=2 anchors from bottom, so y_percent from top -> (100 - y_percent) from bottom
        cap_margin_v = max(20, int(play_res_y * ((100.0 - options.subtitle_y_percent) / 100.0)))
    elif is_vertical:
        # Reels / TikTok / Shorts safe zone: keep captions cleanly above bottom ~27-30% UI overlay
        # (higher when bilingual second line sits below Karaoke so neither line gets covered)
        vertical_bottom_ratio = 0.34 if options.subtitle_translation == "bilingual_en" else 0.31
        cap_margin_v = int(play_res_y * vertical_bottom_ratio)
    else:
        cap_margin_v = int(play_res_y * (0.14 if is_square else 0.10))

    cap_margin_lr = 110 if is_vertical else 70
    safe_caption_width = max(240.0, play_res_x - (2 * cap_margin_lr))

    if wants_hook and _contains_cjk(wrapped_hook):
        hook_font = _resolve_cjk_safe_font(hook_font)
    if wants_hook:
        hook_font_size = _fit_font_size_to_width(
            wrapped_hook.splitlines(),
            font_name=hook_font,
            base_font_size=hook_font_size,
            max_width_px=safe_hook_width,
            outline_width=0,
            min_font_size=28,
        )
    if options.title_y_percent is not None:
        hook_margin_v = max(20, int(play_res_y * (options.title_y_percent / 100.0)))
    elif options.layout == "vertical_split" and is_vertical:
        # Place cleanly below the 720px (37.5%) facecam panel so mouth/chin stay unobstructed
        hook_margin_v = int(play_res_y * 0.385)
    else:
        # Top safe zone: below Reels/TikTok status & tab bar (~0-12%)
        hook_margin_v = int(play_res_y * (0.135 if is_vertical else 0.08))

    wm_font = options.title_font.strip() or "Montserrat"
    wm_font_size = max(24, int((play_res_x * (options.watermark_scale_percent / 100.0)) * 0.24))
    wm_align = _WATERMARK_ASS_ALIGNMENT.get(options.watermark_position, 9)
    wm_primary = _ass_alpha_color("FFFFFF", options.watermark_opacity)
    wm_outline = _ass_alpha_color("000000", min(1.0, options.watermark_opacity * 0.9))

    # Bilingual English translation sits cleanly BELOW Karaoke (Alignment=8 grows downward
    # while Karaoke Alignment=2 grows upward -> zero collision regardless of line wrap!)
    trans_font = options.caption_font.strip() or "Montserrat"
    if cjk_target and options.subtitle_translation == "bilingual_en":
        trans_font = _resolve_cjk_safe_font(trans_font)
    trans_font_size = max(34, int(round(cap_font_size * 0.68)))
    trans_margin_v = max(
        40,
        min(play_res_y - 200, (play_res_y - cap_margin_v) + 16),
    )

    narr_font = options.caption_font.strip() or "Montserrat"
    if wants_intro_commentary and _contains_cjk(intro_commentary_text):
        narr_font = _resolve_cjk_safe_font(narr_font)
    narr_font_size = max(34, int(round(56 * scale_factor)))
    # In overlay_duck mode, keep narrator box in upper-middle so it never collides with Karaoke
    if time_shift_seconds > 0.0:
        narr_align = 2
        narr_margin_v = cap_margin_v
    else:
        narr_align = 8
        narr_margin_v = int(play_res_y * (0.25 if is_vertical else 0.18))

    badge_font = "Montserrat"
    badge_font_size = max(24, int(round(32 * scale_factor)))
    badge_margin_v = int(play_res_y * (0.075 if is_vertical else 0.05))
    total_dur_eff = (
        total_duration_seconds
        if (total_duration_seconds is not None and total_duration_seconds > 0.0)
        else candidate.duration_seconds + max(0.0, time_shift_seconds)
    )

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
            f"Style: Karaoke,{cap_font},{cap_font_size},{theme.primary_color},"
            f"{theme.active_color},{theme.outline_color},{theme.back_color},-1,0,0,0,100,100,0,0,"
            f"{theme.border_style},{theme.outline_width},{theme.shadow},2,"
            f"{cap_margin_lr},{cap_margin_lr},{cap_margin_v},1",
            f"Style: TranslationEn,{trans_font},{trans_font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H00000000,&H80000000,-1,0,0,0,100,100,0,0,"
            f"1,5,2,8,{cap_margin_lr},{cap_margin_lr},{trans_margin_v},1",
            f"Style: HookBanner,{hook_font},{hook_font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H22000000,&H22000000,-1,0,0,0,100,100,0,0,"
            f"3,{hook_box_outline},0,8,{hook_margin_lr},{hook_margin_lr},{hook_margin_v},1",
            f"Style: NarratorIntro,{narr_font},{narr_font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H28101010,&H28101010,-1,0,0,0,100,100,0,0,"
            f"3,14,0,{narr_align},{cap_margin_lr},{cap_margin_lr},{narr_margin_v},1",
            f"Style: EditorialBadge,{badge_font},{badge_font_size},&H00FFFFFF,&H00FFFFFF,"
            f"&H1A1429F2,&H1A1429F2,-1,0,0,0,100,100,1,0,"
            f"3,10,0,7,48,48,{badge_margin_v},1",
            f"Style: Watermark,{wm_font},{wm_font_size},{wm_primary},{wm_primary},"
            f"{wm_outline},&HFF000000,-1,0,0,0,100,100,0,0,"
            f"1,3,1,{wm_align},48,48,48,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []

    if wants_badge:
        events.append(
            f"Dialogue: 3,{format_ass_time(0.0)},{format_ass_time(total_dur_eff)},"
            f"EditorialBadge,,0,0,0,,{escape_ass_text(resolved_badge.upper())}"
        )

    if wants_intro_commentary:
        events.extend(
            _build_narrator_intro_events(
                intro_commentary_text,
                intro_commentary_duration,
                font_name=narr_font,
                font_size=narr_font_size,
                safe_width_px=safe_caption_width,
            )
        )

    if wants_hook:
        hook_end = (
            total_dur_eff
            if options.hook_duration_mode == "entire"
            else min(total_dur_eff, max(0.0, time_shift_seconds) + options.opening_hook_seconds)
        )
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(hook_end)},"
            f"HookBanner,,0,0,0,,{escape_ass_text(wrapped_hook)}"
        )

    if wants_text_wm:
        wm_text = escape_ass_text(options.watermark_text.strip())
        events.append(
            f"Dialogue: 3,{format_ass_time(0.0)},{format_ass_time(total_dur_eff)},"
            f"Watermark,,0,0,0,,{wm_text}"
        )

    if wants_captions:
        karaoke_transcript = transcript
        if options.subtitle_translation == "translate_en" and transcript is not None:
            replaced_segs = [
                seg.model_copy(update={"text": seg.translation_en, "words": []})
                if (seg.translation_en and seg.translation_en.strip())
                else seg
                for seg in transcript.segments
            ]
            karaoke_transcript = transcript.model_copy(update={"segments": replaced_segs})

        words = extract_clip_words(
            karaoke_transcript,
            candidate.start_seconds,
            candidate.end_seconds,
            offset_seconds=options.subtitle_offset_seconds,
        )
        def _measure_karaoke_text(raw_text: str) -> float:
            styled = _apply_text_case(
                raw_text, options.text_case, theme_uppercase=theme.uppercase
            )
            return _estimate_line_width_px(
                styled,
                font_name=cap_font,
                font_size=cap_font_size,
                outline_width=theme.outline_width,
                active_scale=1.08,
            )

        for chunk in _group_karaoke_words(
            words,
            max_words=options.words_per_caption,
            max_line_width_px=safe_caption_width,
            measure_text_fn=_measure_karaoke_text,
        ):
            if not chunk:
                continue
            rendered_chunk_text = " ".join(
                _apply_text_case(w.word, options.text_case, theme_uppercase=theme.uppercase)
                for w in chunk
            )
            fitted_chunk_fs = _fit_font_size_to_width(
                [rendered_chunk_text],
                font_name=cap_font,
                base_font_size=cap_font_size,
                max_width_px=safe_caption_width,
                outline_width=theme.outline_width,
                active_scale=1.08,
                min_font_size=26,
            )
            fs_override = f"{{\\fs{fitted_chunk_fs}}}" if fitted_chunk_fs < cap_font_size else ""
            for active_idx, active_word in enumerate(chunk):
                ev_start = active_word.start
                if active_idx + 1 < len(chunk):
                    ev_end = max(ev_start + 0.04, chunk[active_idx + 1].start)
                else:
                    # Never let a noisy caption end-timestamp freeze one word for > 1.5s
                    ev_end = min(max(ev_start + 0.08, active_word.end), ev_start + 1.5)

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

                shift = max(0.0, time_shift_seconds)
                events.append(
                    f"Dialogue: 1,{format_ass_time(ev_start + shift)},"
                    f"{format_ass_time(ev_end + shift)},"
                    f"Karaoke,,0,0,0,,{fs_override}{' '.join(styled_tokens)}"
                )

        # Bilingual second line: show clean English translation below non-English segments
        if options.subtitle_translation == "bilingual_en" and transcript is not None:
            clip_dur = max(0.1, candidate.duration_seconds)
            trans_entries: list[tuple[float, float, str]] = []
            for seg in transcript.segments:
                en_text = (seg.translation_en or "").strip()
                if not en_text:
                    continue
                if seg.end <= candidate.start_seconds or seg.start >= candidate.end_seconds:
                    continue
                t_start = max(
                    0.0,
                    (seg.start - candidate.start_seconds) + options.subtitle_offset_seconds,
                )
                t_end = min(
                    clip_dur,
                    max(
                        t_start + 0.35,
                        (seg.end - candidate.start_seconds) + options.subtitle_offset_seconds,
                    ),
                )
                if t_start >= clip_dur:
                    continue
                trans_entries.append((t_start, t_end, en_text))

            avg_trans_char_px = max(
                8.0,
                _estimate_line_width_px("a" * 10, font_name=trans_font, font_size=trans_font_size)
                / 10.0,
            )
            wrap_width = max(18, int(safe_caption_width // avg_trans_char_px))
            for idx_t, (t_start, t_end, en_text) in enumerate(trans_entries):
                if idx_t + 1 < len(trans_entries):
                    t_end = min(t_end, max(t_start + 0.15, trans_entries[idx_t + 1][0]))
                wrapped_en_lines = textwrap.wrap(en_text, width=wrap_width, break_long_words=False)[
                    :2
                ]
                fitted_trans_fs = _fit_font_size_to_width(
                    wrapped_en_lines,
                    font_name=trans_font,
                    base_font_size=trans_font_size,
                    max_width_px=safe_caption_width,
                    outline_width=5,
                    min_font_size=24,
                )
                trans_fs_override = (
                    f"{{\\fs{fitted_trans_fs}}}" if fitted_trans_fs < trans_font_size else ""
                )
                wrapped_en = "\n".join(wrapped_en_lines)
                shift = max(0.0, time_shift_seconds)
                events.append(
                    f"Dialogue: 1,{format_ass_time(t_start + shift)},"
                    f"{format_ass_time(t_end + shift)},"
                    f"TranslationEn,,0,0,0,,{trans_fs_override}{escape_ass_text(wrapped_en)}"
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
    if layout in {
        "vertical_crop",
        "vertical_blur",
        "vertical_split",
        "vertical_dual_split",
        "auto_ai",
    }:
        return 1080, 1920
    if layout in {"portrait_crop", "portrait_blur"}:
        return 1080, 1350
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
    dual_split_crops: tuple[str, str] | None = None,
) -> tuple[str | None, str | None, str]:
    """Return `(filter_complex, simple_vf, map_video_label)` for FFmpeg rendering."""
    ass_clause = _build_ass_clause(ass_path, fonts_dir=fonts_dir)
    crop_x = _resolve_crop_x_arg(
        dynamic_crop_x_expr=dynamic_crop_x_expr,
        crop_x_percent=crop_x_percent,
    )

    if layout == "original":
        return None, (ass_clause or None), "[vout]"

    if layout in {"vertical_crop", "portrait_crop", "square_crop", "auto_ai"}:
        out_w, out_h = _layout_dimensions(layout)
        crop_part = f"crop={out_w}:{out_h}:{crop_x}:0" if crop_x else f"crop={out_w}:{out_h}"
        vf = (
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"{crop_part},setsar=1"
        )
        if ass_clause:
            vf = f"{vf},{ass_clause}"
        return None, vf, "[vout]"

    if layout in {"vertical_blur", "portrait_blur", "square_blur"}:
        out_w, out_h = _layout_dimensions(layout)
        if layout == "vertical_blur":
            blur_w, blur_h = 270, 480
        elif layout == "portrait_blur":
            blur_w, blur_h = 270, 338
        else:
            blur_w, blur_h = 270, 270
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

    if layout == "vertical_dual_split":
        top_crop, bot_crop = dual_split_crops or (
            "crop=iw*0.50:ih:0:0",
            "crop=iw*0.50:ih:iw*0.50:0",
        )
        post = f",{ass_clause}" if ass_clause else ""
        fc = (
            "[0:v]split=2[spk_a][spk_b];"
            f"[spk_a]{top_crop},scale=1080:960:force_original_aspect_ratio=increase,"
            "crop=1080:960,setsar=1[top_out];"
            f"[spk_b]{bot_crop},scale=1080:960:force_original_aspect_ratio=increase,"
            "crop=1080:960,setsar=1[bot_out];"
            f"[top_out][bot_out]vstack=inputs=2{post}[vout]"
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
    dual_split_crops: tuple[str, str] | None = None,
    source_channel_name: str = "",
    audio_loudnorm: bool = True,
    intro_vo_path: Path | None = None,
    intro_vo_duration: float = 0.0,
    intro_commentary_text: str = "",
    teaser_start_rel: float = 0.0,
    editorial_badge_text: str = "",
    video_pre_filter: str = "",
    keep_segments: list[KeepSegment] | None = None,
    outro_sfx_duration_seconds: float | None = None,
) -> RenderFilterPlan:
    """Build full video + grade/HDR + tight jump-cuts + cold-open/zoom/bar + audio mix plan."""
    play_w, play_h = _layout_dimensions(options.layout)
    raw_clip_dur = max(0.2, candidate.duration_seconds)

    has_tight_cuts = bool(
        keep_segments
        and (
            len(keep_segments) > 1
            or abs(sum(s.duration for s in keep_segments) - raw_clip_dur) >= 0.30
        )
    )
    clip_dur = (
        round(max(0.2, sum(s.duration for s in keep_segments)), 3)
        if (has_tight_cuts and keep_segments)
        else raw_clip_dur
    )

    has_intro_vo = (
        intro_vo_path is not None and intro_vo_path.is_file() and intro_vo_duration > 0.1
    )
    use_cold_open = has_intro_vo and options.editorial_intro_mode == "cold_open"
    use_overlay_duck = has_intro_vo and options.editorial_intro_mode == "overlay_duck"

    if use_cold_open:
        teaser_dur = round(min(intro_vo_duration + 0.18, max(0.8, clip_dur)), 3)
        safe_teaser_start = round(
            max(0.0, min(max(0.0, clip_dur - teaser_dur), teaser_start_rel)), 3
        )
        time_shift = teaser_dur
        total_dur = round(teaser_dur + clip_dur, 3)
    else:
        teaser_dur = 0.0
        safe_teaser_start = 0.0
        time_shift = 0.0
        total_dur = round(clip_dur, 3)

    ass_candidate = (
        candidate.model_copy(
            update={"end_seconds": round(candidate.start_seconds + clip_dur, 3)}
        )
        if has_tight_cuts
        else candidate
    )
    ass_script = build_ass_script(
        candidate=ass_candidate,
        options=options,
        transcript=transcript,
        play_res_x=play_w,
        play_res_y=play_h,
        time_shift_seconds=time_shift,
        intro_commentary_text=intro_commentary_text if has_intro_vo else "",
        intro_commentary_duration=min(intro_vo_duration, teaser_dur or clip_dur)
        if has_intro_vo
        else 0.0,
        editorial_badge_text=editorial_badge_text,
        total_duration_seconds=total_dur,
    )

    ass_path: Path | None = None
    if ass_script:
        temp_dir.mkdir(parents=True, exist_ok=True)
        ass_path = temp_dir / f"clip_{clip_index:02d}_overlay.ass"
        ass_path.write_text(ass_script, encoding="utf-8")

    cleaned_pre_filter = video_pre_filter.strip()
    has_post_layout_video_fx = (
        bool(cleaned_pre_filter)
        or has_tight_cuts
        or use_cold_open
        or options.enable_dynamic_zoom
        or options.show_progress_bar
    )
    fc_video, simple_vf, map_v = build_layout_filter(
        options.layout,
        facecam_position=options.facecam_position,
        ass_path=None if has_post_layout_video_fx else ass_path,
        fonts_dir=fonts_dir,
        dynamic_crop_x_expr=dynamic_crop_x_expr,
        crop_x_percent=options.crop_x_percent,
        custom_facecam_crop=custom_facecam_crop,
        dual_split_crops=dual_split_crops,
    )

    extra_inputs: list[tuple[list[str], Path]] = []
    next_input_idx = 1

    hook_banner_path: Path | None = None
    hook_banner_idx: int | None = None
    hook_banner_y: int = 0
    if _uses_pill_banner(options):
        pill_text = _resolve_raw_hook_text(candidate, options)
        if pill_text:
            temp_dir.mkdir(parents=True, exist_ok=True)
            pill_target = temp_dir / f"clip_{clip_index:02d}_hook_banner.png"
            pill_font = options.title_font.strip() or "Inter"
            pill_max_lines = 2 if options.hook_text_source == "title" else 3
            hook_banner_path, _bw, bh = render_pill_hook_banner_png(
                text=pill_text,
                style=options.hook_banner_style,
                output_path=pill_target,
                play_res_x=play_w,
                play_res_y=play_h,
                font_name=pill_font,
                font_size=options.title_font_size,
                fonts_dir=fonts_dir,
                max_lines=pill_max_lines,
            )
            if options.title_y_percent is not None:
                raw_y = int(round(play_h * (options.title_y_percent / 100.0)))
            elif options.layout == "vertical_split" and play_h > play_w:
                # Anchor cleanly below the 720px facecam seam so the streamer's chin/mouth
                # remain 100% visible while leaving generous clearance above karaoke captions
                raw_y = 736
            else:
                raw_y = int(round(play_h * (0.135 if play_h > play_w else 0.08)))
            hook_banner_y = max(8, min(max(8, play_h - bh - 8), raw_y))
            hook_banner_idx = next_input_idx
            extra_inputs.append(([], hook_banner_path))
            next_input_idx += 1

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

    source_badge_path: Path | None = None
    source_badge_idx: int | None = None
    badge_label = (options.source_badge_text.strip() or source_channel_name.strip())
    if options.show_source_badge and badge_label:
        temp_dir.mkdir(parents=True, exist_ok=True)
        badge_target = temp_dir / f"clip_{clip_index:02d}_source_badge.png"
        source_badge_path, _sbw, _sbh = render_source_badge_png(
            badge_label,
            badge_target,
            play_res_x=play_w,
            play_res_y=play_h,
            fonts_dir=fonts_dir,
        )
        source_badge_idx = next_input_idx
        extra_inputs.append(([], source_badge_path))
        next_input_idx += 1

    vo_idx: int | None = None
    if has_intro_vo and intro_vo_path is not None:
        vo_idx = next_input_idx
        extra_inputs.append(([], intro_vo_path))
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

    wants_outro_sfx = (
        options.outro_sfx_enabled
        and options.outro_sfx_path is not None
        and options.outro_sfx_path.is_file()
        and options.outro_sfx_volume > 0.0
    )
    outro_sfx_idx: int | None = None
    outro_eff_dur = 0.0
    if wants_outro_sfx and options.outro_sfx_path is not None:
        outro_sfx_idx = next_input_idx
        extra_inputs.append(([], options.outro_sfx_path))
        next_input_idx += 1
        raw_outro_dur = (
            outro_sfx_duration_seconds
            if (outro_sfx_duration_seconds is not None and outro_sfx_duration_seconds > 0.0)
            else 1.5
        )
        outro_eff_dur = round(max(0.2, min(raw_outro_dur, 8.0)), 3)

    base_total_dur = total_dur
    wants_outro_freeze = outro_sfx_idx is not None and options.outro_sfx_mode == "append_freeze"
    if wants_outro_freeze:
        total_dur = round(base_total_dur + outro_eff_dur, 3)

    has_video_overlays = (
        hook_banner_idx is not None
        or wm_idx is not None
        or source_badge_idx is not None
        or has_post_layout_video_fx
        or wants_outro_freeze
    )
    needs_audio_complex = (
        has_tight_cuts
        or bgm_idx is not None
        or sfx_idx is not None
        or outro_sfx_idx is not None
        or vo_idx is not None
    )
    needs_complex = bool(fc_video) or has_video_overlays or needs_audio_complex

    edge_fade_clause = (
        build_audio_edge_fade_clause(base_total_dur, fade_seconds=0.03)
        if options.enable_audio_edge_fades
        else ""
    )

    if not needs_complex:
        # Simple single-input pipeline: optionally adjust volume + 30ms anti-pop fades via `-af`
        audio_parts: list[str] = []
        if abs(options.original_audio_volume - 1.0) > 0.01:
            audio_parts.append(f"volume={options.original_audio_volume:.3f}")
        if edge_fade_clause:
            audio_parts.append(edge_fade_clause)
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
            hook_banner_path=hook_banner_path,
            output_duration_seconds=None,
        )

    # Assemble unified filter_complex: layout -> HDR/grade -> tight cuts -> cold-open/zoom ->
    # ASS subtitles (LAST over video content!) -> pill/progress bar/watermark
    fc_parts: list[str] = []
    if fc_video:
        if has_video_overlays and fc_video.endswith("[vout]"):
            fc_parts.append(fc_video[: -len("[vout]")] + "[vbase]")
            base_v_label = "[vbase]"
        else:
            fc_parts.append(fc_video)
            base_v_label = map_v
    elif simple_vf:
        target_label = "[vbase]" if has_video_overlays else "[vout]"
        fc_parts.append(f"[0:v]{simple_vf}{target_label}")
        base_v_label = target_label
    else:
        if has_video_overlays:
            fc_parts.append("[0:v]null[vbase]")
            base_v_label = "[vbase]"
        else:
            fc_parts.append("[0:v]null[vout]")
            base_v_label = "[vout]"

    if cleaned_pre_filter:
        fc_parts.append(f"{base_v_label}{cleaned_pre_filter}[v_graded]")
        base_v_label = "[v_graded]"

    audio_src_label = "[0:a]"
    if has_tight_cuts and keep_segments:
        fc_parts.extend(
            build_tight_cut_filter_parts(
                keep_segments,
                in_v_label=base_v_label,
                in_a_label="[0:a]",
                out_v_label="[v_tight]",
                out_a_label="[a_tight]",
                fade_seconds=0.03 if options.enable_audio_edge_fades else 0.0,
            )
        )
        base_v_label = "[v_tight]"
        audio_src_label = "[a_tight]"

    zoom_chain = ""
    if options.enable_dynamic_zoom:
        z_scale = options.dynamic_zoom_scale
        half_int = round(options.dynamic_zoom_interval, 3)
        full_cycle = round(half_int * 2.0, 3)
        zoom_chain = (
            f"scale=w='trunc(iw*if(gt(mod(t,{full_cycle:.3f}),{half_int:.3f}),"
            f"{z_scale:.3f},1.0)/2)*2':"
            f"h='trunc(ih*if(gt(mod(t,{full_cycle:.3f}),{half_int:.3f}),"
            f"{z_scale:.3f},1.0)/2)*2':eval=frame,"
            f"crop={play_w}:{play_h}:(iw-{play_w})/2:(ih-{play_h})/2,setsar=1"
        )

    if use_cold_open:
        z_tw = max(play_w, int(round(play_w * 1.08 / 2.0) * 2))
        z_th = max(play_h, int(round(play_h * 1.08 / 2.0) * 2))
        main_zoom_tail = f",{zoom_chain}" if zoom_chain else ""
        fc_parts.append(f"{base_v_label}split=2[v_tsrc][v_msrc]")
        fc_parts.append(
            f"[v_tsrc]trim=start={safe_teaser_start:.3f}:duration={teaser_dur:.3f},"
            f"setpts=PTS-STARTPTS,scale={z_tw}:{z_th},crop={play_w}:{play_h},setsar=1,"
            "eq=brightness=-0.05:contrast=1.06:saturation=1.08[v_teaser]"
        )
        fc_parts.append(
            f"[v_msrc]trim=start=0:duration={clip_dur:.3f},setpts=PTS-STARTPTS"
            f"{main_zoom_tail}[v_main]"
        )
        fc_parts.append("[v_teaser][v_main]concat=n=2:v=1:a=0[v_seq]")
        base_v_label = "[v_seq]"
    elif zoom_chain:
        fc_parts.append(f"{base_v_label}{zoom_chain}[v_zoom]")
        base_v_label = "[v_zoom]"

    if has_post_layout_video_fx and ass_path is not None:
        ass_clause = _build_ass_clause(ass_path, fonts_dir=fonts_dir)
        fc_parts.append(f"{base_v_label}{ass_clause}[v_ass]")
        base_v_label = "[v_ass]"

    if hook_banner_idx is not None:
        enable_clause = ""
        if options.hook_duration_mode == "timed":
            hook_end = min(total_dur, time_shift + options.opening_hook_seconds)
            enable_clause = f":enable='between(t,0,{hook_end:.3f})'"
        fc_parts.append(
            f"{base_v_label}[{hook_banner_idx}:v]"
            f"overlay=(W-w)/2:{hook_banner_y}:format=auto:eof_action=repeat"
            f"{enable_clause}[vhook]"
        )
        base_v_label = "[vhook]"

    if options.show_progress_bar:
        bar_color = _sanitize_ffmpeg_color(options.progress_bar_color)
        bar_h = 10 if play_h >= 1200 else 7
        fc_parts.append(
            f"color=c={bar_color}:s={play_w}x{bar_h}:r=30:d={total_dur:.3f}[pbar]"
        )
        fc_parts.append(
            f"{base_v_label}[pbar]overlay=x='-W+W*t/{total_dur:.3f}':y=0:shortest=1[vpbar]"
        )
        base_v_label = "[vpbar]"

    if wm_idx is not None:
        wm_w = max(48, int(play_w * (options.watermark_scale_percent / 100.0)))
        coords = _watermark_overlay_coords(options.watermark_position)
        fc_parts.append(
            f"[{wm_idx}:v]format=rgba,scale={wm_w}:-1,"
            f"colorchannelmixer=aa={options.watermark_opacity:.2f}[wm_img];"
            f"{base_v_label}[wm_img]overlay={coords}:format=auto:eof_action=repeat[vwm]"
        )
        base_v_label = "[vwm]"

    if source_badge_idx is not None:
        badge_margin_b = (
            116
            if (options.watermark_enabled and options.watermark_position == "bottom_left")
            else 42
        )
        fc_parts.append(
            f"{base_v_label}[{source_badge_idx}:v]"
            f"overlay=36:H-h-{badge_margin_b}:format=auto:eof_action=repeat[vsb]"
        )
        base_v_label = "[vsb]"

    if wants_outro_freeze:
        fc_parts.append(
            f"{base_v_label}tpad=stop_mode=clone:stop_duration={outro_eff_dur:.3f}[v_outro]"
        )
        base_v_label = "[v_outro]"

    if base_v_label != "[vout]" and fc_parts and fc_parts[-1].endswith(base_v_label):
        fc_parts[-1] = fc_parts[-1][: -len(base_v_label)] + "[vout]"

    map_audio_label: str | None = "0:a?"
    if needs_audio_complex:
        mix_labels: list[str] = []
        if use_cold_open and vo_idx is not None:
            intro_fade = (
                build_audio_edge_fade_clause(teaser_dur, fade_seconds=0.03)
                if options.enable_audio_edge_fades
                else ""
            )
            main_fade = (
                build_audio_edge_fade_clause(clip_dur, fade_seconds=0.03)
                if options.enable_audio_edge_fades
                else ""
            )
            intro_fade_tail = f",{intro_fade}" if intro_fade else ""
            main_fade_tail = f",{main_fade}" if main_fade else ""
            fc_parts.append(
                f"{audio_src_label}aformat=sample_rates=48000:channel_layouts=stereo,"
                "asplit=2[a_tsrc][a_msrc]"
            )
            fc_parts.append(
                f"[a_tsrc]atrim=start={safe_teaser_start:.3f}:duration={teaser_dur:.3f},"
                f"asetpts=PTS-STARTPTS,volume={options.voiceover_duck_volume:.3f}"
                f"{intro_fade_tail}[a_tduck]"
            )
            fc_parts.append(
                f"[{vo_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"apad=whole_dur={teaser_dur:.3f},atrim=duration={teaser_dur:.3f},"
                f"asetpts=PTS-STARTPTS,volume={options.voiceover_volume:.3f}[a_vo]"
            )
            fc_parts.append(
                "[a_tduck][a_vo]amix=inputs=2:duration=first:dropout_transition=0:"
                "normalize=0[a_intro]"
            )
            fc_parts.append(
                f"[a_msrc]atrim=start=0:duration={clip_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.original_audio_volume:.3f}{main_fade_tail}[a_main]"
            )
            fc_parts.append("[a_intro][a_main]concat=n=2:v=0:a=1[a_orig]")
            mix_labels.append("[a_orig]")
        elif use_overlay_duck and vo_idx is not None:
            vo_eff_dur = round(min(intro_vo_duration, clip_dur), 3)
            fade_tail = f",{edge_fade_clause}" if edge_fade_clause else ""
            fc_parts.append(
                f"{audio_src_label}aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume='if(lt(t,{vo_eff_dur:.3f}),{options.voiceover_duck_volume:.3f},"
                f"{options.original_audio_volume:.3f})':eval=frame{fade_tail}[a_orig]"
            )
            fc_parts.append(
                f"[{vo_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={vo_eff_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.voiceover_volume:.3f}[a_vo]"
            )
            mix_labels.extend(["[a_orig]", "[a_vo]"])
        else:
            fade_tail = f",{edge_fade_clause}" if (edge_fade_clause and not has_tight_cuts) else ""
            fc_parts.append(
                f"{audio_src_label}volume={options.original_audio_volume:.3f}{fade_tail}[a_orig]"
            )
            mix_labels.append("[a_orig]")

        if bgm_idx is not None:
            fc_parts.append(
                f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={total_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.bgm_volume:.3f}[a_bgm]"
            )
            mix_labels.append("[a_bgm]")

        if sfx_idx is not None:
            fc_parts.append(
                f"[{sfx_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={min(total_dur, 6.0):.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.hook_sfx_volume:.3f}[a_sfx]"
            )
            mix_labels.append("[a_sfx]")

        if outro_sfx_idx is not None:
            if wants_outro_freeze:
                outro_delay_ms = int(round(base_total_dur * 1000))
            else:
                outro_delay_ms = int(round(max(0.0, base_total_dur - outro_eff_dur) * 1000))
            fc_parts.append(
                f"[{outro_sfx_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={outro_eff_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={options.outro_sfx_volume:.3f},"
                f"adelay={outro_delay_ms}|{outro_delay_ms}:all=1[a_outro_sfx]"
            )
            mix_labels.append("[a_outro_sfx]")

        loudnorm_tail = ",loudnorm=I=-14:TP=-1.5:LRA=11" if audio_loudnorm else ""
        if len(mix_labels) == 1:
            fc_parts.append(
                f"{mix_labels[0]}anull{loudnorm_tail}[aout]"
                if loudnorm_tail
                else f"{mix_labels[0]}anull[aout]"
            )
        elif wants_outro_freeze:
            fc_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
                f"duration=longest:dropout_transition=2:normalize=0,"
                f"atrim=duration={total_dur:.3f},asetpts=PTS-STARTPTS{loudnorm_tail}[aout]"
            )
        else:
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
        if edge_fade_clause:
            audio_parts_complex.append(edge_fade_clause)
        if audio_loudnorm:
            audio_parts_complex.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        audio_filter_out = ",".join(audio_parts_complex) if audio_parts_complex else None

    needs_duration_override = use_cold_open or has_tight_cuts or wants_outro_freeze
    return RenderFilterPlan(
        extra_inputs=extra_inputs,
        filter_complex=";".join(fc_parts),
        video_filter=None,
        audio_filter=audio_filter_out,
        map_video_label="[vout]",
        map_audio_label=map_audio_label,
        ass_path=ass_path,
        hook_banner_path=hook_banner_path,
        source_badge_path=source_badge_path,
        output_duration_seconds=total_dur if needs_duration_override else None,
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
