"""Automatic non-English to English subtitle translation (Hybrid AI + local Whisper fallback)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.llm import generate_structured_json
from auto_clipper.models import Transcript, TranscriptSegment

ProgressCallback = Callable[[str], None]

TRANSLATION_SYSTEM_INSTRUCTION = (
    "You are an expert short-form video subtitle translator (TikTok, YouTube Shorts, Reels). "
    "Translate each non-English spoken subtitle segment into punchy, natural, idiomatic English "
    "that preserves slang, humor, and emotion. If a segment is ALREADY natural English (with no "
    "foreign words to translate), return an empty string `\"\"` for `en`. Return strictly valid "
    "JSON matching the requested schema."
)

# Detects non-Latin scripts (CJK, Hiragana/Katakana, Hangul, Arabic, Cyrillic, Thai, Devanagari)
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]"
)


class _TranslatedSegmentItem(BaseModel):
    index: int = Field(..., ge=1, description="1-based segment index from the prompt.")
    en: str = Field(
        default="",
        description="Natural English translation, or empty string if already English.",
    )


class _TranslatedBatchResponse(BaseModel):
    translations: list[_TranslatedSegmentItem] = Field(default_factory=list)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _is_english_language_code(lang: str) -> bool:
    code = (lang or "").strip().lower()
    return code == "en" or code.startswith("en-") or code.startswith("en_")


def needs_english_translation(
    transcript: Transcript,
    *,
    clip_start: float | None = None,
    clip_end: float | None = None,
) -> bool:
    """Return True if the target transcript slice is non-English or contains non-Latin script."""
    if not transcript.segments:
        return False

    target_segs = [
        seg
        for seg in transcript.segments
        if (clip_start is None or seg.end > clip_start)
        and (clip_end is None or seg.start < clip_end)
        and seg.text.strip()
    ]
    if not target_segs:
        return False

    # Already translated
    if all(seg.translation_en is not None for seg in target_segs):
        return False

    if not _is_english_language_code(transcript.language):
        return True

    # Even when main language is English, translate if any segment uses non-Latin script (e.g. CJK)
    return any(_NON_LATIN_SCRIPT_RE.search(seg.text) for seg in target_segs)


def _attach_whisper_fallback_translations(
    segments: list[TranscriptSegment],
    target_indices: list[int],
    *,
    media_path: Path,
    cut_start: float,
    cut_end: float,
    time_offset_seconds: float,
    settings: Settings,
    ffmpeg_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[TranscriptSegment]:
    """Fallback: run local `faster-whisper` with `task='translate'` and map onto segments."""
    from auto_clipper.transcribe import transcribe_clip_slice

    translated_tr = transcribe_clip_slice(
        media_path,
        cut_start,
        cut_end,
        settings,
        time_offset_seconds=time_offset_seconds,
        ffmpeg_bin=ffmpeg_bin,
        task="translate",
        progress_callback=progress_callback,
    )
    if not translated_tr.segments:
        return segments

    updated = list(segments)
    for orig_idx in target_indices:
        seg = updated[orig_idx]
        overlapping = [
            t_seg.text.strip()
            for t_seg in translated_tr.segments
            if t_seg.end > seg.start and t_seg.start < seg.end and t_seg.text.strip()
        ]
        if overlapping:
            en_text = " ".join(overlapping).strip()
            if en_text.lower() != seg.text.strip().lower():
                updated[orig_idx] = seg.model_copy(update={"translation_en": en_text})
    return updated


def translate_clip_transcript_to_english(
    transcript: Transcript,
    settings: Settings,
    *,
    clip_start: float | None = None,
    clip_end: float | None = None,
    media_path: Path | None = None,
    cut_start: float | None = None,
    cut_end: float | None = None,
    time_offset_seconds: float = 0.0,
    ffmpeg_bin: str | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 1.5,
) -> Transcript:
    """Attach natural English `translation_en` to non-English segments in `[clip_start, clip_end]`.

    Uses the active LLM provider (Gemini 4 / OpenRouter / OpenAI / Ollama) first for idiomatic
    bilingual subtitles, falling back cleanly to local `faster-whisper` (`task='translate'`) if
    no LLM is configured or a network error occurs.
    """
    if not needs_english_translation(transcript, clip_start=clip_start, clip_end=clip_end):
        return transcript

    target_indices = [
        idx
        for idx, seg in enumerate(transcript.segments)
        if (clip_start is None or seg.end > clip_start)
        and (clip_end is None or seg.start < clip_end)
        and seg.text.strip()
        and seg.translation_en is None
    ]
    if not target_indices:
        return transcript

    updated_segments = list(transcript.segments)

    # Primary engine: active LLM structured JSON batch translation (fast & idiomatic)
    if client is not None or settings.is_llm_configured():
        lines = [
            f"{local_i}. {updated_segments[orig_i].text.strip()}"
            for local_i, orig_i in enumerate(target_indices, start=1)
        ]
        prompt = (
            f"Source transcript language: `{transcript.language}`.\n"
            "Translate each numbered subtitle line below into concise, natural English suitable "
            "for short-form bilingual video subtitles.\n"
            "- Keep each translation concise (match spoken pacing).\n"
            "- If a line is ALREADY natural English, set `en` to `\"\"` (empty string).\n\n"
            "Lines:\n" + "\n".join(lines)
        )
        _notify(
            progress_callback,
            f"Menerjemahkan {len(target_indices)} baris subtitle non-Inggris ke Bahasa Inggris...",
        )
        try:
            clean_json, _ = generate_structured_json(
                settings=settings,
                prompt=prompt,
                schema=_TranslatedBatchResponse.model_json_schema(),
                system_instruction=TRANSLATION_SYSTEM_INSTRUCTION,
                client=client,
                retry_delay_seconds=retry_delay_seconds,
                progress_callback=progress_callback,
            )
            if clean_json.strip():
                parsed = _TranslatedBatchResponse.model_validate_json(clean_json)
                for item in parsed.translations:
                    pos = item.index - 1
                    if 0 <= pos < len(target_indices):
                        orig_idx = target_indices[pos]
                        en_clean = item.en.strip()
                        orig_clean = updated_segments[orig_idx].text.strip()
                        # Avoid showing duplicate English when original is already identical
                        if en_clean and en_clean.lower() != orig_clean.lower():
                            updated_segments[orig_idx] = updated_segments[orig_idx].model_copy(
                                update={"translation_en": en_clean}
                            )
                        else:
                            updated_segments[orig_idx] = updated_segments[orig_idx].model_copy(
                                update={"translation_en": ""}
                            )
                return transcript.model_copy(update={"segments": updated_segments})
        except Exception:
            pass

    # Local offline fallback: faster-whisper native `task='translate'`
    if (
        media_path is not None
        and media_path.is_file()
        and cut_start is not None
        and cut_end is not None
    ):
        try:
            _notify(
                progress_callback,
                "Beralih ke terjemahan lokal Whisper (`task=translate`) ke Bahasa Inggris...",
            )
            updated_segments = _attach_whisper_fallback_translations(
                updated_segments,
                target_indices,
                media_path=media_path,
                cut_start=cut_start,
                cut_end=cut_end,
                time_offset_seconds=time_offset_seconds,
                settings=settings,
                ffmpeg_bin=ffmpeg_bin,
                progress_callback=progress_callback,
            )
        except Exception:
            pass

    return transcript.model_copy(update={"segments": updated_segments})
