"""Interactive per-clip subtitle editing, Karaoke word-timing resync, and `.srt` export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.align import transcribe_clip_slice_stable
from auto_clipper.audio_ai import transcribe_clip_with_gemini_audio
from auto_clipper.config import Settings
from auto_clipper.ingest import _find_cached_video, download_audio_section
from auto_clipper.models import (
    ClipManifest,
    SubtitleSource,
    SubtitleTargetLanguage,
    SubtitleTranslationMode,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
)
from auto_clipper.styling import _tokenize_segment_text
from auto_clipper.transcribe import transcribe_with_groq_whisper
from auto_clipper.translate import translate_clip_transcript

ProgressCallback = Callable[[str], None]


def format_srt_time(seconds: float) -> str:
    """Format seconds into SubRip timestamp `HH:MM:SS,mmm`."""
    clamped = max(0.0, seconds)
    total_ms = int(round(clamped * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def extract_clip_segments(
    transcript: Transcript | None,
    clip_start: float,
    clip_end: float,
) -> list[TranscriptSegment]:
    """Extract deep-copied segments overlapping `[clip_start, clip_end]`, clamped to bounds."""
    if transcript is None or not transcript.segments or clip_end <= clip_start:
        return []

    extracted: list[TranscriptSegment] = []
    for seg in transcript.segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue
        cleaned_text = seg.text.strip()
        if not cleaned_text:
            continue
        s_clamped = round(max(clip_start, seg.start), 3)
        e_clamped = round(min(clip_end, max(s_clamped + 0.05, seg.end)), 3)
        words: list[WordTimestamp] = []
        for w in seg.words:
            if w.end <= clip_start or w.start >= clip_end:
                continue
            tok = w.word.strip()
            if not tok:
                continue
            ws = round(max(s_clamped, w.start), 3)
            we = round(min(e_clamped, max(ws + 0.02, w.end)), 3)
            if ws <= we:
                words.append(WordTimestamp(start=ws, end=we, word=tok))
        extracted.append(
            TranscriptSegment(
                start=s_clamped,
                end=e_clamped,
                text=cleaned_text,
                words=words,
                translation_en=seg.translation_en,
            )
        )
    return extracted


def _distribute_words(tokens: list[str], start: float, end: float) -> list[WordTimestamp]:
    """Distribute `WordTimestamp` spans proportionally by token length across `[start, end]`."""
    if not tokens:
        return []
    span = max(0.05, end - start)
    weights = [max(1.0, float(len(tok)) + 1.0) for tok in tokens]
    total_w = sum(weights) or 1.0
    words: list[WordTimestamp] = []
    cursor = start
    for idx, (tok, wgt) in enumerate(zip(tokens, weights, strict=True)):
        if idx == len(tokens) - 1:
            w_end = end
        else:
            w_end = min(end, max(cursor + 0.02, cursor + span * (wgt / total_w)))
        w_start = min(w_end, cursor)
        words.append(WordTimestamp(start=round(w_start, 3), end=round(w_end, 3), word=tok))
        cursor = w_end
    return words


def resync_segment_words(
    segment: TranscriptSegment,
    new_text: str,
    *,
    new_start: float | None = None,
    new_end: float | None = None,
    new_translation: str | None = None,
) -> TranscriptSegment:
    """Update segment text/bounds/translation and resync Karaoke word timings smoothly."""
    s_val = round(max(0.0, segment.start if new_start is None else new_start), 3)
    e_raw = segment.end if new_end is None else new_end
    e_val = round(max(s_val + 0.05, e_raw), 3)
    cleaned_text = " ".join(new_text.strip().split())
    tr_val = (
        segment.translation_en
        if new_translation is None
        else (new_translation.strip() or None)
    )

    unchanged_text = cleaned_text == " ".join(segment.text.strip().split())
    unchanged_time = abs(s_val - segment.start) < 0.005 and abs(e_val - segment.end) < 0.005
    if unchanged_text and unchanged_time and segment.words:
        return segment.model_copy(
            update={
                "start": s_val,
                "end": e_val,
                "text": cleaned_text,
                "translation_en": tr_val,
            }
        )

    tokens = _tokenize_segment_text(cleaned_text)
    words = _distribute_words(tokens, s_val, e_val)
    return TranscriptSegment(
        start=s_val,
        end=e_val,
        text=cleaned_text,
        words=words,
        translation_en=tr_val,
    )


def segments_to_editor_rows(
    segments: list[TranscriptSegment],
    *,
    clip_start: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert absolute transcript segments into relative rows suitable for `st.data_editor`."""
    rows: list[dict[str, Any]] = []
    for seg in segments:
        rows.append(
            {
                "start_rel": round(max(0.0, seg.start - clip_start), 2),
                "end_rel": round(max(0.05, seg.end - clip_start), 2),
                "text": seg.text.strip(),
                "translation": (seg.translation_en or "").strip(),
            }
        )
    return rows


def apply_edited_rows_to_segments(
    original_segments: list[TranscriptSegment],
    edited_rows: list[dict[str, Any]],
    *,
    clip_start: float,
) -> list[TranscriptSegment]:
    """Convert edited table rows back into absolute-timestamp `TranscriptSegment` items."""
    result: list[TranscriptSegment] = []
    for idx, row in enumerate(edited_rows):
        raw_text = str(row.get("text") or "").strip()
        if not raw_text:
            continue
        try:
            s_rel = max(0.0, float(row.get("start_rel", 0.0)))
        except (TypeError, ValueError):
            s_rel = 0.0
        try:
            e_rel = max(s_rel + 0.05, float(row.get("end_rel", s_rel + 1.0)))
        except (TypeError, ValueError):
            e_rel = s_rel + 1.0
        raw_tr = row.get("translation")
        tr_clean = str(raw_tr).strip() if raw_tr is not None else ""
        abs_s = round(clip_start + s_rel, 3)
        abs_e = round(clip_start + e_rel, 3)

        base_seg = (
            original_segments[idx]
            if idx < len(original_segments)
            else TranscriptSegment(start=abs_s, end=abs_e, text=raw_text)
        )
        updated = resync_segment_words(
            base_seg,
            raw_text,
            new_start=abs_s,
            new_end=abs_e,
            new_translation=tr_clean,
        )
        result.append(updated)

    result.sort(key=lambda s: (s.start, s.end))
    return result


def segments_to_srt(
    segments: list[TranscriptSegment],
    *,
    clip_start: float = 0.0,
    translation_mode: SubtitleTranslationMode = "none",
) -> str:
    """Serialize transcript segments into standard SubRip (`.srt`) format."""
    blocks: list[str] = []
    counter = 1
    for seg in segments:
        orig_text = seg.text.strip()
        tr_text = (seg.translation_en or "").strip()
        if translation_mode == "translate_en":
            payload = tr_text or orig_text
        elif (
            translation_mode == "bilingual_en"
            and tr_text
            and tr_text.lower() != orig_text.lower()
        ):
            payload = f"{orig_text}\n{tr_text}"
        else:
            payload = orig_text
        if not payload.strip():
            continue
        s_val = max(0.0, seg.start - clip_start)
        e_val = max(s_val + 0.05, seg.end - clip_start)
        blocks.append(
            f"{counter}\n{format_srt_time(s_val)} --> {format_srt_time(e_val)}\n{payload}"
        )
        counter += 1
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def save_srt_sidecar(
    video_path: Path,
    segments: list[TranscriptSegment],
    *,
    clip_start: float = 0.0,
    translation_mode: SubtitleTranslationMode = "none",
) -> Path | None:
    """Write `<video_stem>.srt` alongside `video_path` when `segments` is non-empty."""
    srt_content = segments_to_srt(
        segments,
        clip_start=clip_start,
        translation_mode=translation_mode,
    )
    if not srt_content:
        return None
    target = video_path.with_suffix(".srt")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(srt_content, encoding="utf-8")
    return target


def prepare_clip_subtitles(
    manifest: ClipManifest,
    clip_index: int,
    settings: Settings,
    *,
    subtitle_source: SubtitleSource = "captions",
    translation_mode: SubtitleTranslationMode = "none",
    target_language: SubtitleTargetLanguage = "en",
    progress_callback: ProgressCallback | None = None,
) -> list[TranscriptSegment]:
    """Fetch or reuse editable per-clip transcript segments (with optional translation)."""
    cand = manifest.candidates[clip_index]
    needs_tr = translation_mode != "none"

    if cand.subtitle_override:
        segs = [s.model_copy(deep=True) for s in cand.subtitle_override]
        if needs_tr and any(s.translation_en is None for s in segs):
            tr = translate_clip_transcript(
                Transcript(language="auto", segments=segs),
                settings,
                target_language=target_language,
                clip_start=cand.start_seconds,
                clip_end=cand.end_seconds,
                progress_callback=progress_callback,
            )
            return tr.segments
        return segs

    if subtitle_source == "captions" and manifest.transcript_path.is_file():
        full_tr = Transcript.model_validate_json(
            manifest.transcript_path.read_text(encoding="utf-8")
        )
        segs = extract_clip_segments(full_tr, cand.start_seconds, cand.end_seconds)
        if needs_tr and segs:
            tr = translate_clip_transcript(
                Transcript(language=full_tr.language, segments=segs),
                settings,
                target_language=target_language,
                clip_start=cand.start_seconds,
                clip_end=cand.end_seconds,
                progress_callback=progress_callback,
            )
            return tr.segments
        return segs

    # Resolve clip media (cached full video or lightweight audio slice for audio-only YouTube)
    stem = manifest.source.video_id or manifest.source.local_path.stem
    cached_full = (
        _find_cached_video(settings.inputs_dir, stem) if manifest.source.is_audio_only else None
    )
    temp_slice: Path | None = None
    ffmpeg_exe = settings.resolve_ffmpeg_bin()
    try:
        if cached_full is not None:
            media_path = cached_full
            cut_s, cut_e = cand.start_seconds, cand.end_seconds
        elif manifest.source.is_audio_only and manifest.source.source_type == "youtube":
            temp_slice, offset = download_audio_section(
                manifest.source.original_input,
                cand.start_seconds,
                cand.end_seconds,
                settings.temp_dir,
                section_stem=f"{stem}_subedit_{clip_index + 1:02d}",
                video_duration=manifest.source.duration_seconds,
                ffmpeg_bin=settings.ffmpeg_bin,
                cookies_file=settings.resolve_cookies_file(),
                progress_callback=progress_callback,
            )
            media_path = temp_slice
            cut_s = max(0.0, cand.start_seconds - offset)
            cut_e = max(cut_s + 0.5, cand.end_seconds - offset)
        else:
            media_path = manifest.source.local_path
            cut_s, cut_e = cand.start_seconds, cand.end_seconds

        clip_tr: Transcript | None = None
        if subtitle_source == "gemini_audio":
            clip_tr = transcribe_clip_with_gemini_audio(
                media_path,
                cut_s,
                cut_e,
                settings,
                time_offset_seconds=cand.start_seconds,
                include_english_translation=needs_tr and target_language == "en",
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
        elif subtitle_source == "groq_whisper" and settings.groq_api_key:
            clip_tr = transcribe_with_groq_whisper(
                media_path,
                settings,
                start_seconds=cut_s,
                end_seconds=cut_e,
                time_offset_seconds=cand.start_seconds,
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
        else:
            clip_tr = transcribe_clip_slice_stable(
                media_path,
                cut_s,
                cut_e,
                settings,
                time_offset_seconds=cand.start_seconds,
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )

        if needs_tr and clip_tr.segments and any(
            s.translation_en is None for s in clip_tr.segments
        ):
            clip_tr = translate_clip_transcript(
                clip_tr,
                settings,
                target_language=target_language,
                clip_start=cand.start_seconds,
                clip_end=cand.end_seconds,
                media_path=media_path,
                cut_start=cut_s,
                cut_end=cut_e,
                time_offset_seconds=cand.start_seconds,
                ffmpeg_bin=ffmpeg_exe,
                progress_callback=progress_callback,
            )
        return extract_clip_segments(clip_tr, cand.start_seconds, cand.end_seconds)
    finally:
        if temp_slice is not None and temp_slice.exists():
            try:
                temp_slice.unlink()
            except OSError:
                pass
