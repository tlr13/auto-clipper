"""Word-level forced alignment & karaoke timestamp stabilization via `stable-ts`."""

from __future__ import annotations

import difflib
import importlib.util
import re
import subprocess
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from auto_clipper.config import Settings
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp
from auto_clipper.styling import _tokenize_segment_text
from auto_clipper.transcribe import transcribe_clip_slice

ProgressCallback = Callable[[str], None]

_NORM_RE = re.compile(r"[^\w]+")
_TEMPORAL_WINDOW_SECONDS = 2.5


def _notify(callback: ProgressCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


def is_stable_ts_available() -> bool:
    """Return True when `stable_whisper` (`stable-ts`) is importable in the environment."""
    return importlib.util.find_spec("stable_whisper") is not None


@lru_cache(maxsize=2)
def _load_stable_faster_whisper(model_name: str, device: str, compute_type: str) -> Any:
    """Load and cache a `stable_whisper.load_faster_whisper` model across clips."""
    import stable_whisper

    return stable_whisper.load_faster_whisper(
        model_name,
        device=device,
        compute_type=compute_type,
    )


def _extract_pcm_slice(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    ffmpeg_exe: str,
) -> np.ndarray:
    """Decode `[start_seconds, end_seconds]` directly to 16 kHz mono float32 PCM via FFmpeg."""
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return np.array([], dtype=np.float32)

    cmd = [
        ffmpeg_exe,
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
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=90)
    if res.returncode != 0 or not res.stdout:
        return np.array([], dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def transcribe_clip_slice_stable(
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    time_offset_seconds: float = 0.0,
    ffmpeg_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Transcribe `[start_seconds, end_seconds]` using `stable-ts` + `faster-whisper`.

    Falls back cleanly to `transcribe_clip_slice` if `stable-ts` is unavailable or errors.
    """
    duration = end_seconds - start_seconds
    if duration <= 0.2 or not media_path.is_file():
        return Transcript(language="auto", segments=[])

    if not is_stable_ts_available():
        return transcribe_clip_slice(
            media_path,
            start_seconds,
            end_seconds,
            settings,
            time_offset_seconds=time_offset_seconds,
            ffmpeg_bin=ffmpeg_bin,
            progress_callback=progress_callback,
        )

    ffmpeg_exe = ffmpeg_bin or settings.resolve_ffmpeg_bin()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg is required to extract clip audio for subtitle sync.")

    audio = _extract_pcm_slice(media_path, start_seconds, end_seconds, ffmpeg_exe)
    if len(audio) < 800:
        return Transcript(language="auto", segments=[])

    _notify(
        progress_callback,
        f"Menstabilkan timing kata per kata (`stable-ts` + `{settings.whisper_model}`)...",
    )
    try:
        model = _load_stable_faster_whisper(
            settings.whisper_model,
            settings.whisper_device,
            settings.whisper_compute_type,
        )
        try:
            result = model.transcribe(
                audio,
                vad=settings.whisper_vad_filter,
                regroup=True,
                word_timestamps=True,
            )
        except TypeError:
            result = model.transcribe(audio, word_timestamps=True)
    except Exception as exc:
        _notify(
            progress_callback,
            f"stable-ts gagal ({exc}), beralih ke Whisper standar...",
        )
        return transcribe_clip_slice(
            media_path,
            start_seconds,
            end_seconds,
            settings,
            time_offset_seconds=time_offset_seconds,
            ffmpeg_bin=ffmpeg_exe,
            progress_callback=progress_callback,
        )

    detected_lang = getattr(result, "language", None) or "auto"
    raw_segments = getattr(result, "segments", None) or []
    segments: list[TranscriptSegment] = []

    for seg in raw_segments:
        text = (getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        words: list[WordTimestamp] = []
        raw_words = getattr(seg, "words", None) or []
        prev_end = time_offset_seconds
        for w in raw_words:
            w_text = (getattr(w, "word", "") or "").strip()
            if not w_text:
                continue
            w_start = max(prev_end, time_offset_seconds + float(w.start))
            w_end = max(w_start + 0.04, time_offset_seconds + float(w.end))
            words.append(
                WordTimestamp(
                    start=round(w_start, 3),
                    end=round(w_end, 3),
                    word=w_text,
                )
            )
            prev_end = w_end

        seg_start = max(0.0, time_offset_seconds + float(seg.start))
        seg_end = max(seg_start + 0.04, time_offset_seconds + float(seg.end))
        if words:
            seg_start = min(seg_start, words[0].start)
            seg_end = max(seg_end, words[-1].end)
        segments.append(
            TranscriptSegment(
                start=round(seg_start, 3),
                end=round(seg_end, 3),
                text=text,
                words=words,
            )
        )

    return Transcript(language=detected_lang, segments=segments)


def _normalize_token(token: str) -> str:
    return _NORM_RE.sub("", token.lower())


def _interpolate_span(
    tokens: list[str],
    start: float,
    end: float,
) -> list[WordTimestamp]:
    """Distribute `tokens` proportionally by character weight across `[start, end]`."""
    if not tokens:
        return []
    span = max(0.04 * len(tokens), end - start)
    weights = [max(1.0, float(len(tok)) + 1.0) for tok in tokens]
    total_w = sum(weights) or 1.0
    out: list[WordTimestamp] = []
    cursor = start
    for idx, (tok, wgt) in enumerate(zip(tokens, weights, strict=True)):
        if idx == len(tokens) - 1:
            w_end = max(cursor + 0.02, start + span)
        else:
            w_end = max(cursor + 0.02, cursor + span * (wgt / total_w))
        out.append(WordTimestamp(start=round(cursor, 3), end=round(w_end, 3), word=tok))
        cursor = w_end
    return out


def align_words_to_reference(
    segments: list[TranscriptSegment],
    ref_words: list[WordTimestamp],
) -> list[TranscriptSegment]:
    """Align segment word timestamps to acoustic `ref_words` via monotonic sequence matching.

    Preserves segment text and `translation_en` while anchoring matching tokens to exact
    spoken timestamps (within a temporal plausibility window) and smoothly interpolating
    any unmatched tokens between surrounding anchors.
    """
    if not segments or not ref_words:
        return segments

    flat_targets: list[tuple[int, int, str, str]] = []
    seg_tokens_list: list[list[str]] = []
    for seg_idx, seg in enumerate(segments):
        toks = _tokenize_segment_text(seg.text)
        seg_tokens_list.append(toks)
        for tok_idx, tok in enumerate(toks):
            flat_targets.append((seg_idx, tok_idx, tok, _normalize_token(tok)))

    if not flat_targets:
        return segments

    target_norms = [item[3] for item in flat_targets]
    ref_norms = [_normalize_token(w.word) for w in ref_words]

    matcher = difflib.SequenceMatcher(None, target_norms, ref_norms, autojunk=False)
    # Map (seg_idx, tok_idx) -> (ref_start, ref_end)
    anchors: dict[tuple[int, int], tuple[float, float]] = {}
    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            seg_idx, tok_idx, _, norm = flat_targets[i1 + offset]
            if not norm:
                continue
            ref_w = ref_words[j1 + offset]
            seg = segments[seg_idx]
            if (
                ref_w.start >= seg.start - _TEMPORAL_WINDOW_SECONDS
                and ref_w.end <= seg.end + _TEMPORAL_WINDOW_SECONDS
            ):
                anchors[(seg_idx, tok_idx)] = (ref_w.start, ref_w.end)

    aligned_segments: list[TranscriptSegment] = []
    for seg_idx, seg in enumerate(segments):
        toks = seg_tokens_list[seg_idx]
        if not toks:
            aligned_segments.append(seg)
            continue

        seg_anchor_indices = [i for i in range(len(toks)) if (seg_idx, i) in anchors]
        if not seg_anchor_indices:
            if seg.words:
                aligned_segments.append(seg)
            else:
                fallback_words = _interpolate_span(toks, seg.start, seg.end)
                aligned_segments.append(seg.model_copy(update={"words": fallback_words}))
            continue

        new_words: list[WordTimestamp | None] = [None] * len(toks)
        for i in seg_anchor_indices:
            a_start, a_end = anchors[(seg_idx, i)]
            new_words[i] = WordTimestamp(
                start=round(a_start, 3),
                end=round(max(a_start + 0.02, a_end), 3),
                word=toks[i],
            )

        # Interpolate leading unanchored tokens
        first_idx = seg_anchor_indices[0]
        if first_idx > 0:
            first_word = new_words[first_idx]
            assert first_word is not None
            lead_end = first_word.start
            lead_start = min(seg.start, max(0.0, lead_end - 0.12 * first_idx))
            for k, wt in enumerate(_interpolate_span(toks[:first_idx], lead_start, lead_end)):
                new_words[k] = wt

        # Interpolate gaps between anchors
        for pos in range(len(seg_anchor_indices) - 1):
            left_idx = seg_anchor_indices[pos]
            right_idx = seg_anchor_indices[pos + 1]
            if right_idx - left_idx <= 1:
                continue
            left_w = new_words[left_idx]
            right_w = new_words[right_idx]
            assert left_w is not None and right_w is not None
            gap_start = left_w.end
            gap_end = max(gap_start + 0.04 * (right_idx - left_idx - 1), right_w.start)
            mid_toks = toks[left_idx + 1 : right_idx]
            for k, wt in enumerate(_interpolate_span(mid_toks, gap_start, gap_end)):
                new_words[left_idx + 1 + k] = wt

        # Interpolate trailing unanchored tokens
        last_idx = seg_anchor_indices[-1]
        if last_idx < len(toks) - 1:
            last_w = new_words[last_idx]
            assert last_w is not None
            tail_toks = toks[last_idx + 1 :]
            tail_start = last_w.end
            tail_end = max(tail_start + 0.12 * len(tail_toks), seg.end)
            for k, wt in enumerate(_interpolate_span(tail_toks, tail_start, tail_end)):
                new_words[last_idx + 1 + k] = wt

        # Enforce strictly non-decreasing monotonic bounds
        final_words: list[WordTimestamp] = []
        cursor = 0.0
        for wt in new_words:
            assert wt is not None
            ws = max(cursor, wt.start)
            we = max(ws + 0.02, wt.end)
            final_words.append(
                WordTimestamp(start=round(ws, 3), end=round(we, 3), word=wt.word)
            )
            cursor = we

        new_seg_start = min(seg.start, final_words[0].start) if final_words else seg.start
        new_seg_end = max(seg.end, final_words[-1].end) if final_words else seg.end
        aligned_segments.append(
            seg.model_copy(
                update={
                    "start": round(new_seg_start, 3),
                    "end": round(max(new_seg_start + 0.05, new_seg_end), 3),
                    "words": final_words,
                }
            )
        )

    return aligned_segments


def align_transcript_to_audio(
    transcript: Transcript,
    media_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    time_offset_seconds: float = 0.0,
    ffmpeg_bin: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Transcript:
    """Align existing `transcript` words to exact spoken audio using `stable-ts`."""
    if (
        not transcript.segments
        or (end_seconds - start_seconds) <= 0.2
        or not media_path.is_file()
    ):
        return transcript

    _notify(
        progress_callback,
        "Menyelaraskan timing karaoke per-kata dengan `stable-ts`...",
    )
    ref_tr = transcribe_clip_slice_stable(
        media_path,
        start_seconds,
        end_seconds,
        settings,
        time_offset_seconds=time_offset_seconds,
        ffmpeg_bin=ffmpeg_bin,
        progress_callback=None,
    )
    ref_words = [w for seg in ref_tr.segments for w in seg.words]
    if not ref_words:
        return transcript

    aligned_segs = align_words_to_reference(transcript.segments, ref_words)
    return transcript.model_copy(update={"segments": aligned_segs})
