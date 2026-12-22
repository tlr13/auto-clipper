"""Multimodal Gemini Audio transcription & bilingual translation for mixed-language clips."""

from __future__ import annotations

import base64
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.llm import (
    build_gemini_client,
    create_gemini_interaction_with_fallback,
    generate_structured_json,
    strip_json_fences,
)
from auto_clipper.models import CaptionLanguage, Transcript, TranscriptSegment
from auto_clipper.social import PLATFORM_SAFE_PROMPT_RULES, sanitize_platform_safe_text

ProgressCallback = Callable[[str], None]

GEMINI_AUDIO_SYSTEM_INSTRUCTION = (
    "You are an expert multilingual short-form video subtitle transcriber and translator "
    "(TikTok, YouTube Shorts, Instagram Reels). You listen directly to spoken audio and handle "
    "mid-sentence code-switching accurately (English, Mandarin Chinese, Indonesian, Japanese, "
    "Korean, Spanish, etc.) without ever forcing non-English speech into phonetic English guesses. "
    "Return strictly valid JSON matching the requested schema."
)

_SPEAKER_NOISE_RE = re.compile(r"^>+$")


class _GeminiAudioSegmentItem(BaseModel):
    start: float = Field(..., ge=0.0, description="Segment start time in seconds from 0.0.")
    end: float = Field(..., gt=0.0, description="Segment end time in seconds.")
    text: str = Field(..., description="Exact spoken words in their true original language/script.")
    translation_en: str = Field(
        default="",
        description="Natural English translation for non-English speech, or empty if English.",
    )


class _GeminiAudioTranscriptResponse(BaseModel):
    language: str = Field(
        default="auto",
        description="Detected language code(s), e.g. 'en', 'id', 'zh', or 'zh, en'.",
    )
    segments: list[_GeminiAudioSegmentItem] = Field(default_factory=list)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def extract_clip_mp3_bytes(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    ffmpeg_bin: str = "ffmpeg",
    bitrate: str = "48k",
) -> bytes:
    """Extract `[start_seconds, end_seconds]` as compact 16 kHz mono MP3 bytes in memory."""
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return b""

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        bitrate,
        "-f",
        "mp3",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=90)
    if res.returncode != 0 or not res.stdout:
        return b""
    return res.stdout


def transcribe_clip_with_gemini_audio(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    time_offset_seconds: float = 0.0,
    include_english_translation: bool = True,
    ffmpeg_bin: str | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 1.5,
) -> Transcript:
    """Transcribe a short clip directly from audio via Gemini Interactions API.

    Ideal for code-switching or accented multilingual clips (e.g., English + Mandarin/Indonesian)
    where Whisper locks onto a single language and hallucinates phonetic words.
    """
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return Transcript(language="auto", segments=[])

    ffmpeg_exe = ffmpeg_bin or settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg is required to extract clip audio for Gemini Audio subtitles.")

    mp3_bytes = extract_clip_mp3_bytes(
        media_path,
        start_seconds,
        end_seconds,
        ffmpeg_bin=ffmpeg_exe,
    )
    if len(mp3_bytes) < 512:
        return Transcript(language="auto", segments=[])

    genai_client = client if client is not None else build_gemini_client(settings)
    b64_audio = base64.b64encode(mp3_bytes).decode("ascii")

    translation_rule = (
        "4. For EVERY non-English or mixed-language utterance, write a concise, natural English "
        "translation in `translation_en`. If a segment is ALREADY pure natural English, set "
        "`translation_en` to empty string `\"\"`.\n"
        if include_english_translation
        else "4. Leave `translation_en` as empty string `\"\"`.\n"
    )

    prompt_text = (
        f"Transcribe this {duration:.1f}-second audio clip into short, tightly-timed subtitle "
        f"segments with exact timestamps in seconds (`0.0` to `{duration:.1f}`).\n"
        "Rules:\n"
        "1. Keep segments short and punchy (1 to 7 words / 1 to 3 seconds each) so subtitles "
        "sync tightly with the speaker.\n"
        "2. Speakers may switch languages mid-clip (e.g. English, Mandarin Chinese, Indonesian, "
        "Japanese, Korean, Spanish). ALWAYS transcribe each utterance in the true language/script "
        "actually spoken—NEVER force Mandarin or other non-English speech into English-sounding "
        "words!\n"
        "3. Skip background music, silence, or unintelligible noise. Never output bracketed "
        "stage directions like `[Music]` or `[In Mandarin]`.\n"
        f"{translation_rule}"
        "5. Ensure `0.0 <= start < end <= duration` and segments are in chronological order."
    )

    multimodal_input = [
        {"type": "text", "text": prompt_text},
        {
            "type": "audio",
            "data": b64_audio,
            "mime_type": "audio/mp3",
        },
    ]

    _notify(
        progress_callback,
        f"Mentranskrip audio campur bahasa via Gemini Multimodal (`{settings.gemini_model}`)...",
    )
    interaction, used_model = create_gemini_interaction_with_fallback(
        genai_client,
        primary_model=settings.gemini_model,
        fallback_model=settings.gemini_fallback_model,
        prompt=multimodal_input,  # type: ignore[arg-type]
        schema=_GeminiAudioTranscriptResponse.model_json_schema(),
        system_instruction=GEMINI_AUDIO_SYSTEM_INSTRUCTION,
        retry_delay_seconds=retry_delay_seconds,
        progress_callback=progress_callback,
    )
    raw_output = getattr(interaction, "output_text", None) or ""
    clean_json = strip_json_fences(raw_output)
    if not clean_json.strip():
        return Transcript(language="auto", segments=[])

    parsed = _GeminiAudioTranscriptResponse.model_validate_json(clean_json)
    segments: list[TranscriptSegment] = []
    for item in parsed.segments:
        text_clean = item.text.strip()
        if not text_clean or _SPEAKER_NOISE_RE.match(text_clean):
            continue
        rel_start = max(0.0, min(duration - 0.05, float(item.start)))
        rel_end = max(rel_start + 0.15, min(duration, float(item.end)))
        en_clean = item.translation_en.strip() if include_english_translation else ""
        if en_clean and en_clean.lower() == text_clean.lower():
            en_clean = ""

        segments.append(
            TranscriptSegment(
                start=round(time_offset_seconds + rel_start, 3),
                end=round(time_offset_seconds + rel_end, 3),
                text=text_clean,
                words=[],
                translation_en=en_clean if include_english_translation else None,
            )
        )

    segments.sort(key=lambda s: s.start)
    _notify(
        progress_callback,
        f"Gemini Audio ({used_model}) menangkap {len(segments)} segmen "
        f"(bahasa: `{parsed.language}`).",
    )
    return Transcript(language=parsed.language or "auto", segments=segments)


class ClipTitleMetadata(BaseModel):
    """Auto-generated short-form title, hook line, and summary for a manual clip slice."""

    title: str = Field(..., description="Short, punchy clip title (3-8 words, <= 65 chars).")
    hook_line: str = Field(
        default="",
        description="Scroll-stopping opening hook or key quote from the clip (<= 100 chars).",
    )
    reason: str = Field(
        default="",
        description="Brief 1-sentence explanation of what happens in this clip.",
    )


class _GeminiAudioWithMetaResponse(BaseModel):
    language: str = Field(
        default="auto",
        description="Detected language code(s), e.g. 'en', 'id', 'zh', or 'zh, en'.",
    )
    title: str = Field(
        ...,
        description="Short, catchy, platform-safe short-form title (3-8 words, <= 65 chars).",
    )
    hook_line: str = Field(
        default="",
        description="Catchy opening hook or punchy spoken quote from this clip (<= 100 chars).",
    )
    reason: str = Field(
        default="",
        description="Concise 1-sentence summary of what happens in this clip.",
    )
    segments: list[_GeminiAudioSegmentItem] = Field(default_factory=list)


_TITLE_LANG_RULES: dict[str, str] = {
    "auto": (
        "Write `title`, `hook_line`, and `reason` in the SAME main language spoken in the clip."
    ),
    "en": "Write `title`, `hook_line`, and `reason` in natural, punchy English (global audience).",
    "id": "Write `title`, `hook_line`, and `reason` in natural, punchy Bahasa Indonesia.",
}


def _clean_generated_metadata(
    meta: ClipTitleMetadata,
    *,
    safe_mode: bool,
    fallback_title: str,
) -> ClipTitleMetadata:
    """Normalize length, strip quotes, and optionally sanitize moderation triggers."""
    title = meta.title.strip().strip("\"'")
    hook = meta.hook_line.strip().strip("\"'")
    reason = meta.reason.strip()
    if safe_mode:
        title = sanitize_platform_safe_text(title)
        hook = sanitize_platform_safe_text(hook)
        reason = sanitize_platform_safe_text(reason)
    if len(title) > 72:
        title = title[:69].rstrip(" ,;:-") + "..."
    if len(hook) > 120:
        hook = hook[:117].rstrip(" ,;:-") + "..."
    if not title:
        title = fallback_title
    return ClipTitleMetadata(
        title=title,
        hook_line=hook,
        reason=reason or "Judul & hook dibuat otomatis dari potongan klip.",
    )


def generate_clip_metadata_from_audio(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    source_title: str = "",
    creator_name: str = "",
    language: CaptionLanguage = "auto",
    safe_mode: bool = True,
    include_transcript: bool = True,
    include_english_translation: bool = False,
    time_offset_seconds: float = 0.0,
    fallback_title: str = "Momen Pilihan",
    ffmpeg_bin: str | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 1.5,
) -> tuple[ClipTitleMetadata, Transcript]:
    """Listen directly to `[start_seconds, end_seconds]` via Gemini Audio to create title/hook.

    When `include_transcript=True`, also returns tightly-timed subtitle segments (and optional
    English translations) in the exact same single Gemini Multimodal call—zero extra API calls!
    """
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return (
            ClipTitleMetadata(title=fallback_title, hook_line="", reason=""),
            Transcript(language="auto", segments=[]),
        )

    ffmpeg_exe = ffmpeg_bin or settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg is required to extract clip audio for Gemini Audio analysis.")

    mp3_bytes = extract_clip_mp3_bytes(
        media_path,
        start_seconds,
        end_seconds,
        ffmpeg_bin=ffmpeg_exe,
    )
    if len(mp3_bytes) < 512:
        return (
            ClipTitleMetadata(title=fallback_title, hook_line="", reason=""),
            Transcript(language="auto", segments=[]),
        )

    genai_client = client if client is not None else build_gemini_client(settings)
    b64_audio = base64.b64encode(mp3_bytes).decode("ascii")

    lang_rule = _TITLE_LANG_RULES.get(language, _TITLE_LANG_RULES["auto"])
    source_hint = (
        f'Source stream/video title: "{source_title.strip()}"\n' if source_title.strip() else ""
    )
    clean_creator = creator_name.strip()
    creator_hint = f'Streamer / Creator: "{clean_creator}"\n' if clean_creator else ""
    creator_title_rule = (
        f"Naturally mention the streamer/creator name `{clean_creator}` in `title` "
        f'(e.g. "{clean_creator} ..."), '
        if clean_creator
        else ""
    )
    safety_block = f"\n{PLATFORM_SAFE_PROMPT_RULES}\n" if safe_mode else ""

    if include_transcript:
        translation_rule = (
            "   - For EVERY non-English or mixed-language utterance, write a concise natural "
            "English translation in `translation_en`; leave empty `\"\"` if already English.\n"
            if include_english_translation
            else "   - Leave `translation_en` as empty string `\"\"`.\n"
        )
        transcript_block = (
            f"4. Also transcribe the spoken audio into short, tightly-timed `segments` "
            f"(`0.0` to `{duration:.1f}` seconds, 1-7 words each, true original language/script, "
            "skip music/silence/stage directions):\n"
            f"{translation_rule}"
        )
    else:
        transcript_block = "4. Return an empty list `[]` for `segments`.\n"

    prompt_text = (
        f"Listen to this {duration:.1f}-second livestream/video clip and generate a viral, "
        "click-worthy short-form title + opening hook for Reels/TikTok/YouTube Shorts.\n"
        f"{source_hint}"
        f"{creator_hint}"
        "Rules:\n"
        f"1. {lang_rule}\n"
        f"2. `title`: {creator_title_rule}punchy 3-8 words (max 60 chars) summarizing the "
        "highlight/reaction (no hashtags, no quotes, readable as a bold Hook Banner).\n"
        "3. `hook_line`: catchy opening quote or intriguing reaction line (max 95 chars). "
        "`reason`: concise 1-sentence explanation of what happens in this clip.\n"
        f"{transcript_block}"
        f"{safety_block}"
    )

    multimodal_input = [
        {"type": "text", "text": prompt_text},
        {
            "type": "audio",
            "data": b64_audio,
            "mime_type": "audio/mp3",
        },
    ]

    _notify(
        progress_callback,
        f"Mendengarkan potongan klip ({duration:.1f} dtk) via Gemini Multimodal "
        f"untuk membuat judul & hook otomatis...",
    )
    interaction, used_model = create_gemini_interaction_with_fallback(
        genai_client,
        primary_model=settings.gemini_model,
        fallback_model=settings.gemini_fallback_model,
        prompt=multimodal_input,  # type: ignore[arg-type]
        schema=_GeminiAudioWithMetaResponse.model_json_schema(),
        system_instruction=GEMINI_AUDIO_SYSTEM_INSTRUCTION,
        retry_delay_seconds=retry_delay_seconds,
        progress_callback=progress_callback,
    )
    raw_output = getattr(interaction, "output_text", None) or ""
    clean_json = strip_json_fences(raw_output)
    if not clean_json.strip():
        return (
            ClipTitleMetadata(title=fallback_title, hook_line="", reason=""),
            Transcript(language="auto", segments=[]),
        )

    parsed = _GeminiAudioWithMetaResponse.model_validate_json(clean_json)
    meta = _clean_generated_metadata(
        ClipTitleMetadata(
            title=parsed.title,
            hook_line=parsed.hook_line,
            reason=parsed.reason,
        ),
        safe_mode=safe_mode,
        fallback_title=fallback_title,
    )

    segments: list[TranscriptSegment] = []
    if include_transcript:
        for item in parsed.segments:
            text_clean = item.text.strip()
            if not text_clean or _SPEAKER_NOISE_RE.match(text_clean):
                continue
            rel_start = max(0.0, min(duration - 0.05, float(item.start)))
            rel_end = max(rel_start + 0.15, min(duration, float(item.end)))
            en_clean = item.translation_en.strip() if include_english_translation else ""
            if en_clean and en_clean.lower() == text_clean.lower():
                en_clean = ""
            segments.append(
                TranscriptSegment(
                    start=round(time_offset_seconds + rel_start, 3),
                    end=round(time_offset_seconds + rel_end, 3),
                    text=text_clean,
                    words=[],
                    translation_en=en_clean if include_english_translation else None,
                )
            )
        segments.sort(key=lambda s: s.start)

    _notify(
        progress_callback,
        f"Judul otomatis ({used_model}): '{meta.title}'"
        + (f" ({len(segments)} segmen subtitle)" if segments else ""),
    )
    return meta, Transcript(language=parsed.language or "auto", segments=segments)


def generate_clip_metadata_from_transcript(
    transcript_excerpt: str,
    settings: Settings,
    *,
    source_title: str = "",
    creator_name: str = "",
    duration_seconds: float = 30.0,
    language: CaptionLanguage = "auto",
    safe_mode: bool = True,
    fallback_title: str = "Momen Pilihan",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 1.5,
) -> ClipTitleMetadata:
    """Generate a punchy title, hook, and reason from spoken clip text using the active LLM."""
    cleaned_excerpt = transcript_excerpt.strip()
    if not cleaned_excerpt:
        return ClipTitleMetadata(title=fallback_title, hook_line="", reason="")

    lang_rule = _TITLE_LANG_RULES.get(language, _TITLE_LANG_RULES["auto"])
    source_hint = (
        f'Source stream/video title: "{source_title.strip()}"\n' if source_title.strip() else ""
    )
    clean_creator = creator_name.strip()
    creator_hint = f'Streamer / Creator: "{clean_creator}"\n' if clean_creator else ""
    creator_title_rule = (
        f"Naturally mention the streamer/creator name `{clean_creator}` in `title`, "
        if clean_creator
        else ""
    )
    safety_block = f"\n{PLATFORM_SAFE_PROMPT_RULES}\n" if safe_mode else ""

    prompt = (
        f"Create a catchy short-form title and opening hook for this {duration_seconds:.1f}-second "
        "clip based on its spoken transcript.\n"
        f"{source_hint}"
        f"{creator_hint}"
        f"Spoken transcript:\n{cleaned_excerpt[:2400]}\n\n"
        "Rules:\n"
        f"1. {lang_rule}\n"
        f"2. `title`: {creator_title_rule}punchy 3-8 words (max 60 chars), no hashtags, "
        "ideal for a bold Hook Banner.\n"
        "3. `hook_line`: short punchy quote or curiosity line (max 95 chars).\n"
        "4. `reason`: concise 1-sentence summary of what happens in this clip.\n"
        f"{safety_block}"
    )

    _notify(progress_callback, "Membuat judul & hook otomatis dari transkrip klip...")
    clean_json, _used = generate_structured_json(
        settings=settings,
        prompt=prompt,
        schema=ClipTitleMetadata.model_json_schema(),
        system_instruction=(
            "You write high-retention, platform-safe short-form clip titles and hooks for "
            "TikTok, YouTube Shorts, and Reels. Return strictly valid JSON."
        ),
        client=client,
        retry_delay_seconds=retry_delay_seconds,
        progress_callback=progress_callback,
    )
    if not clean_json.strip():
        return ClipTitleMetadata(title=fallback_title, hook_line="", reason="")

    parsed = ClipTitleMetadata.model_validate_json(clean_json)
    return _clean_generated_metadata(
        parsed,
        safe_mode=safe_mode,
        fallback_title=fallback_title,
    )


def heuristic_title_from_transcript(
    transcript: Transcript | None,
    start_seconds: float,
    end_seconds: float,
    *,
    safe_mode: bool = True,
    fallback_title: str = "Momen Pilihan",
) -> ClipTitleMetadata:
    """Offline 0-token fallback: derive a clean short title & hook from clip spoken segments."""
    if transcript is None or not transcript.segments:
        return ClipTitleMetadata(
            title=fallback_title,
            hook_line="",
            reason="Klip dipilih manual berdasarkan timestamp.",
        )

    lines: list[str] = []
    for seg in transcript.segments:
        if seg.end > start_seconds and seg.start < end_seconds:
            text = re.sub(r"\s+", " ", seg.text).strip()
            if text and not _SPEAKER_NOISE_RE.match(text):
                lines.append(text)

    if not lines:
        return ClipTitleMetadata(
            title=fallback_title,
            hook_line="",
            reason="Klip dipilih manual berdasarkan timestamp.",
        )

    # Pick the first reasonably informative line (at least 3 words if available)
    best_line = next((line for line in lines if len(line.split()) >= 3), lines[0])
    words = best_line.split()
    raw_title = " ".join(words[:7]).strip(" ,;:-")
    if len(words) > 7 and not raw_title.endswith(("!", "?", ".")):
        raw_title += "..."

    hook_line = " ".join(lines[:2])[:100].strip()
    return _clean_generated_metadata(
        ClipTitleMetadata(
            title=raw_title,
            hook_line=hook_line,
            reason="Judul dibuat otomatis dari dialog utama potongan klip (mode offline).",
        ),
        safe_mode=safe_mode,
        fallback_title=fallback_title,
    )
