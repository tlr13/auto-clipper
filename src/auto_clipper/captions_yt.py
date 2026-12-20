"""Fast YouTube caption extractor (`json3` word-timed captions before Whisper fallback)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.config import resolve_binary, resolve_ytdlp_js_opts
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp

ProgressCallback = Callable[[str], None]

_MAX_SINGLE_WORD_SECONDS = 1.25
_SPEAKER_MARKER_RE = re.compile(r"^>+$")


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _clean_caption_token(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    return cleaned


def _reconstruct_words_from_offset_segs(
    segs: list[Any],
    *,
    base_start: float,
    event_end: float,
) -> list[WordTimestamp]:
    """Reconstruct complete words from `json3` segs, merging sub-word typewriter chunks.

    YouTube live/manual rollup `json3` captions often stream 1-2 character chunks like
    `"Wa"`, `"it"`, `","`, `" c"`, `"ha"`, `"t,"` where ONLY leading whitespace denotes
    a new word boundary. Preserving whitespace before splitting keeps every word intact
    and caps trailing display-linger durations (`dDurationMs` ~5-6s) to natural speech.
    """
    # Each raw word entry tracks `(start_s, last_chunk_s, text)`
    merged_words: list[list[Any]] = []
    current_word: list[Any] | None = None

    def _flush_current() -> None:
        nonlocal current_word
        if current_word is not None:
            text = str(current_word[2]).strip()
            if text and not _SPEAKER_MARKER_RE.match(text):
                merged_words.append([current_word[0], current_word[1], text])
            current_word = None

    for seg in segs:
        if not isinstance(seg, dict):
            continue
        raw_utf8 = str(seg.get("utf8", ""))
        if not raw_utf8:
            continue

        normalized = raw_utf8.replace("\r", " ").replace("\n", " ")
        if not normalized.strip():
            _flush_current()
            continue

        offset_s = max(0.0, float(seg.get("tOffsetMs", 0.0)) / 1000.0)
        chunk_t = base_start + offset_s
        starts_with_space = normalized[0].isspace()
        ends_with_space = normalized[-1].isspace()
        pieces = normalized.split()
        if not pieces:
            _flush_current()
            continue

        for piece_idx, piece in enumerate(pieces):
            if piece_idx == 0 and not starts_with_space and current_word is not None:
                # Continuation of the previous sub-word chunk (e.g. "Wa" + "it" + ",")
                current_word[1] = max(float(current_word[1]), chunk_t)
                current_word[2] = f"{current_word[2]}{piece}"
            else:
                _flush_current()
                current_word = [chunk_t, chunk_t, piece]

        if ends_with_space:
            _flush_current()

    _flush_current()

    tokens: list[WordTimestamp] = []
    for idx, (w_start, w_last_t, w_text) in enumerate(merged_words):
        if idx + 1 < len(merged_words):
            next_start = float(merged_words[idx + 1][0])
            natural_end = max(w_start + 0.08, float(w_last_t) + 0.35)
            w_end = min(next_start, natural_end, w_start + _MAX_SINGLE_WORD_SECONDS)
            w_end = max(w_start + 0.04, w_end)
        else:
            # Cap trailing word so YouTube's 5-6s on-screen linger does not freeze subtitles
            natural_end = max(float(w_last_t) + 0.45, w_start + 0.50)
            w_end = min(event_end, natural_end, w_start + _MAX_SINGLE_WORD_SECONDS)
            w_end = max(w_start + 0.10, w_end)

        tokens.append(
            WordTimestamp(
                start=round(w_start, 3),
                end=round(w_end, 3),
                word=w_text,
            )
        )
    return tokens


def parse_json3_captions(
    payload: dict[str, Any],
    *,
    language: str = "auto",
    max_segment_seconds: float = 7.0,
    max_gap_seconds: float = 1.2,
) -> Transcript:
    """Parse a YouTube `json3` subtitle payload into clean word-timed `TranscriptSegment`s."""
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        return Transcript(language=language, segments=[])

    # Step 1: Extract ordered word-level tokens (merging sub-word rollup chunks cleanly)
    tokens: list[WordTimestamp] = []
    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list) or not segs:
            continue

        t_start_ms = ev.get("tStartMs")
        if t_start_ms is None:
            continue
        base_start = max(0.0, float(t_start_ms) / 1000.0)
        dur_ms = ev.get("dDurationMs")
        base_dur = max(0.2, float(dur_ms) / 1000.0) if dur_ms is not None else 2.5

        # Look ahead for next real speech event start to bound durations cleanly
        next_start: float | None = None
        for nxt in raw_events[idx + 1 : idx + 8]:
            if not isinstance(nxt, dict) or nxt.get("tStartMs") is None:
                continue
            nxt_segs = nxt.get("segs")
            if not isinstance(nxt_segs, list) or not any(
                isinstance(s, dict) and str(s.get("utf8", "")).strip() for s in nxt_segs
            ):
                continue
            cand = float(nxt["tStartMs"]) / 1000.0
            if cand > base_start:
                next_start = cand
                break

        event_end = base_start + base_dur
        if next_start is not None:
            event_end = min(event_end, max(base_start + 0.15, next_start))

        has_offsets = any(isinstance(s, dict) and "tOffsetMs" in s for s in segs)
        if has_offsets:
            tokens.extend(
                _reconstruct_words_from_offset_segs(
                    segs,
                    base_start=base_start,
                    event_end=event_end,
                )
            )
        else:
            full_text = _clean_caption_token(
                "".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict))
            )
            if not full_text:
                continue
            words_list = [w for w in full_text.split() if not _SPEAKER_MARKER_RE.match(w)]
            if not words_list:
                continue
            span = max(0.15, event_end - base_start)
            per_word = span / max(1, len(words_list))
            for j, sub_word in enumerate(words_list):
                w_start = base_start + j * per_word
                w_end = base_start + (j + 1) * per_word
                tokens.append(
                    WordTimestamp(
                        start=round(w_start, 3),
                        end=round(max(w_start + 0.04, w_end), 3),
                        word=sub_word,
                    )
                )

    if not tokens:
        return Transcript(language=language, segments=[])

    # Step 2: Group tokens into natural sentence-like segments (~3-7s)
    segments: list[TranscriptSegment] = []
    bucket: list[WordTimestamp] = []

    def _flush() -> None:
        if not bucket:
            return
        seg_text = " ".join(w.word for w in bucket).strip()
        if seg_text:
            segments.append(
                TranscriptSegment(
                    start=bucket[0].start,
                    end=max(bucket[0].start, bucket[-1].end),
                    text=seg_text,
                    words=list(bucket),
                )
            )
        bucket.clear()

    for tok in tokens:
        if bucket:
            gap = tok.start - bucket[-1].end
            span = tok.end - bucket[0].start
            ends_sentence = bucket[-1].word.endswith((".", "!", "?"))
            if (
                gap > max_gap_seconds
                or span > max_segment_seconds
                or (ends_sentence and span >= 2.5)
            ):
                _flush()
        bucket.append(tok)
    _flush()

    return Transcript(language=language, segments=segments)


def _pick_caption_language(
    info: dict[str, Any],
    preferred_langs: tuple[str, ...],
) -> tuple[str | None, bool]:
    """Return `(lang_code, is_auto)` picking manual captions first, then auto-captions."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    video_lang = str(info.get("language") or "").strip().lower()

    search_order: list[str] = []
    if video_lang:
        search_order.append(video_lang)
        if "-" in video_lang:
            search_order.append(video_lang.split("-")[0])
    for lang in preferred_langs:
        if lang not in search_order:
            search_order.append(lang)

    for source_dict, is_auto in ((manual, False), (auto, True)):
        if not isinstance(source_dict, dict):
            continue
        for lang in search_order:
            if lang in source_dict:
                return lang, is_auto
            for key in source_dict:
                if key.lower().startswith(f"{lang}-"):
                    return key, is_auto

    # Fallback: pick first available non-live-chat language if any
    for source_dict, is_auto in ((manual, False), (auto, True)):
        if isinstance(source_dict, dict):
            for key in source_dict:
                if key != "live_chat":
                    return key, is_auto
    return None, False


def fetch_youtube_captions(
    url: str,
    temp_dir: Path,
    *,
    video_id: str | None = None,
    info_dict: dict[str, Any] | None = None,
    preferred_langs: tuple[str, ...] = ("id", "en"),
    ffmpeg_bin: str | None = None,
    cookies_file: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Transcript | None:
    """Download and parse YouTube word-timed `json3` captions, returning None if unavailable."""
    try:
        import yt_dlp
    except ImportError:  # pragma: no cover
        return None

    temp_dir.mkdir(parents=True, exist_ok=True)
    resolved_ffmpeg = resolve_binary(ffmpeg_bin or "ffmpeg")
    base_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        **resolve_ytdlp_js_opts(),
    }
    if resolved_ffmpeg:
        base_opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).parent)
    if cookies_file is not None and cookies_file.is_file():
        base_opts["cookiefile"] = str(cookies_file)

    info = info_dict
    if info is None:
        try:
            with yt_dlp.YoutubeDL(base_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception:
            return None

    if not isinstance(info, dict):
        return None

    lang_code, is_auto = _pick_caption_language(info, preferred_langs)
    if not lang_code:
        return None

    vid = video_id or str(info.get("id") or "yt_cap")
    _notify(
        progress_callback,
        f"Mengambil YouTube captions instan ({lang_code}, "
        f"{'auto' if is_auto else 'manual'}) tanpa menunggu Whisper...",
    )

    out_prefix = temp_dir / f"{vid}_cap"
    dl_opts: dict[str, Any] = {
        **base_opts,
        "skip_download": True,
        "writesubtitles": not is_auto,
        "writeautomaticsub": is_auto,
        "subtitleslangs": [lang_code],
        "subtitlesformat": "json3",
        "outtmpl": str(out_prefix),
    }

    cap_files: list[Path] = []
    try:
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.extract_info(url, download=True)

        cap_files = sorted(temp_dir.glob(f"{vid}_cap*.json3"))
        if not cap_files:
            return None

        payload = json.loads(cap_files[0].read_text(encoding="utf-8"))
        transcript = parse_json3_captions(payload, language=lang_code)
        if not transcript.segments:
            return None
        _notify(
            progress_callback,
            f"YouTube captions berhasil diambil ({len(transcript.segments)} segmen, word-timed).",
        )
        return transcript
    except Exception:
        return None
    finally:
        for f in cap_files:
            try:
                f.unlink()
            except OSError:
                pass
