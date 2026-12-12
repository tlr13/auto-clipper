"""Fast YouTube caption extractor (`json3` word-timed captions before Whisper fallback)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.config import resolve_binary
from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _clean_caption_token(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    return cleaned


def parse_json3_captions(
    payload: dict[str, Any],
    *,
    language: str = "auto",
    max_segment_seconds: float = 7.0,
    max_gap_seconds: float = 1.2,
) -> Transcript:
    """Parse a YouTube `json3` subtitle payload into word-timed `TranscriptSegment`s."""
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        return Transcript(language=language, segments=[])

    # Step 1: Extract ordered word-level tokens (or cue-level tokens if no offsets)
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

        # Look ahead for next event start to bound durations cleanly
        next_start: float | None = None
        for nxt in raw_events[idx + 1 : idx + 5]:
            if isinstance(nxt, dict) and nxt.get("tStartMs") is not None:
                cand = float(nxt["tStartMs"]) / 1000.0
                if cand > base_start:
                    next_start = cand
                    break

        event_end = base_start + base_dur
        if next_start is not None:
            event_end = min(event_end, max(base_start + 0.15, next_start))

        has_offsets = any(isinstance(s, dict) and "tOffsetMs" in s for s in segs)
        if has_offsets:
            seg_entries: list[tuple[float, str]] = []
            for s in segs:
                if not isinstance(s, dict):
                    continue
                txt = _clean_caption_token(str(s.get("utf8", "")))
                if not txt:
                    continue
                offset_s = max(0.0, float(s.get("tOffsetMs", 0.0)) / 1000.0)
                seg_entries.append((base_start + offset_s, txt))

            for j, (w_start, w_text) in enumerate(seg_entries):
                if j + 1 < len(seg_entries):
                    w_end = max(w_start + 0.05, seg_entries[j + 1][0])
                else:
                    w_end = max(w_start + 0.12, event_end)
                for sub_word in w_text.split():
                    tokens.append(
                        WordTimestamp(
                            start=round(w_start, 3),
                            end=round(w_end, 3),
                            word=sub_word,
                        )
                    )
        else:
            full_text = _clean_caption_token(
                "".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict))
            )
            if not full_text:
                continue
            words_list = full_text.split()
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
