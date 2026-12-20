"""Tight micro-pacing: dead-air & filler jump-cut removal + output-timeline subtitle remapping.

Inspired by `browser-use/video-use`'s core audio-first cut craft:
- Removes long internal dead-air silences (>= threshold) and standalone verbal fillers
  ('umm', 'uh', 'eee', etc.) using word-level timestamps—never cutting mid-word.
- Applies safe edge padding (30-200ms working window) and 30ms audio micro-fades (`afade`) at
  every jump-cut boundary so cuts never pop.
- Remaps every remaining segment & `WordTimestamp` cleanly onto the new shortened output
  timeline (`output_time = word.start - seg_start + seg_offset`) so karaoke subtitles remain
  100% frame-accurate after jump-cuts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from auto_clipper.models import Transcript, TranscriptSegment, WordTimestamp

FILLER_WORDS: frozenset[str] = frozenset(
    {
        # English hesitation fillers
        "um",
        "umm",
        "ummm",
        "uh",
        "uhh",
        "uhhh",
        "er",
        "err",
        "erm",
        "hmm",
        "hmmm",
        # Indonesian hesitation fillers
        "ee",
        "eee",
        "eeee",
        "ehh",
        "em",
        "emm",
        "emmm",
        "anu",
    }
)

_CLEAN_TOKEN_RE = re.compile(r"[^a-zA-Z0-9]+")


@dataclass(frozen=True)
class KeepSegment:
    """A relative time range `[start, end]` inside a clip `[0, clip_dur]` kept after jump-cuts."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def is_filler_word(word: str) -> bool:
    """Return True if `word` is an isolated hesitation filler (never matches real words)."""
    normalized = _CLEAN_TOKEN_RE.sub("", word.strip().lower())
    return bool(normalized) and normalized in FILLER_WORDS


def _gap_is_acoustically_quiet(
    rms_frames: list[float],
    gap_start: float,
    gap_end: float,
    *,
    clip_ref_rms: float,
    frame_seconds: float,
    quiet_rms_ratio: float,
) -> bool:
    """Return True only when `[gap_start, gap_end]` is genuinely silent (not loud gameplay/SFX)."""
    if not rms_frames or clip_ref_rms <= 0.0:
        return True
    i0 = max(0, int(gap_start / frame_seconds))
    i1 = min(len(rms_frames), max(i0 + 1, int(gap_end / frame_seconds)))
    window = rms_frames[i0:i1]
    if not window:
        return True
    ordered = sorted(window)
    p75 = ordered[int((len(ordered) - 1) * 0.75)]
    return p75 <= (clip_ref_rms * quiet_rms_ratio)


def compute_tight_keep_segments(
    transcript: Transcript | None,
    clip_start: float,
    clip_end: float,
    *,
    min_silence_gap: float = 0.70,
    edge_pad: float = 0.08,
    remove_fillers: bool = True,
    min_total_savings: float = 0.35,
    max_cuts: int = 18,
    rms_frames: list[float] | None = None,
    rms_frame_seconds: float = 0.02,
    quiet_rms_ratio: float = 0.32,
) -> tuple[list[KeepSegment], float]:
    """Compute kept relative ranges `[start, end]` inside `[0, clip_dur]` after cutting dead air.

    Returns `(keep_segments, removed_seconds)`. When `rms_frames` is supplied (from 8 kHz audio
    RMS), any non-speech gap containing loud audio (explosions, gunfire, laughter, gameplay SFX,
    music) is automatically preserved so action clips are never chopped down.
    """
    clip_dur = max(0.1, round(clip_end - clip_start, 3))
    full_span = [KeepSegment(start=0.0, end=clip_dur)]
    if transcript is None or not transcript.segments:
        return full_span, 0.0

    # Collect word-level spans strictly inside [clip_start, clip_end]
    rel_words: list[tuple[float, float, str]] = []
    for seg in transcript.segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue
        if not seg.words:
            # Segment lacks word-level timestamps -> keep the entire segment intact
            s_rel = max(0.0, seg.start - clip_start)
            e_rel = min(clip_dur, seg.end - clip_start)
            if e_rel > s_rel:
                rel_words.append((s_rel, e_rel, seg.text.strip()))
            continue
        for w in seg.words:
            if w.end <= clip_start or w.start >= clip_end:
                continue
            tok = w.word.strip()
            if not tok:
                continue
            if remove_fillers and is_filler_word(tok):
                continue
            w_s = max(0.0, w.start - clip_start)
            w_e = min(clip_dur, max(w_s + 0.04, w.end - clip_start))
            rel_words.append((w_s, w_e, tok))

    if not rel_words:
        return full_span, 0.0

    rel_words.sort(key=lambda item: (item[0], item[1]))

    # Group consecutive kept words whenever the silence gap is below `min_silence_gap`
    raw_spans: list[tuple[float, float]] = []
    cur_s, cur_e, _ = rel_words[0]
    for w_s, w_e, _ in rel_words[1:]:
        if (w_s - cur_e) >= min_silence_gap:
            raw_spans.append((cur_s, cur_e))
            cur_s, cur_e = w_s, w_e
        else:
            cur_e = max(cur_e, w_e)
    raw_spans.append((cur_s, cur_e))

    # Apply safe edge padding (30-200ms window) and merge spans that touch or overlap
    pad = max(0.03, min(0.20, edge_pad))
    padded: list[KeepSegment] = []
    for s, e in raw_spans:
        ps = round(max(0.0, s - pad), 3)
        pe = round(min(clip_dur, e + pad), 3)
        if padded and ps <= padded[-1].end + 0.12:
            padded[-1] = KeepSegment(start=padded[-1].start, end=max(padded[-1].end, pe))
        elif (pe - ps) >= 0.18:
            padded.append(KeepSegment(start=ps, end=pe))

    if not padded:
        return full_span, 0.0

    # Acoustic safety check: NEVER cut non-speech gaps that contain audible gameplay/action/SFX!
    if rms_frames and len(rms_frames) >= 10:
        ordered_all = sorted(rms_frames)
        clip_ref_rms = ordered_all[len(ordered_all) // 2]
        if clip_ref_rms > 0.0:
            # Preserve audible intro before first spoken word
            if padded[0].start > 0.0 and not _gap_is_acoustically_quiet(
                rms_frames,
                0.0,
                padded[0].start,
                clip_ref_rms=clip_ref_rms,
                frame_seconds=rms_frame_seconds,
                quiet_rms_ratio=quiet_rms_ratio,
            ):
                padded[0] = KeepSegment(start=0.0, end=padded[0].end)

            # Preserve audible internal gaps (e.g. explosions, shooting, laughs, reactions)
            acoustically_safe: list[KeepSegment] = [padded[0]]
            for nxt in padded[1:]:
                prev = acoustically_safe[-1]
                if not _gap_is_acoustically_quiet(
                    rms_frames,
                    prev.end,
                    nxt.start,
                    clip_ref_rms=clip_ref_rms,
                    frame_seconds=rms_frame_seconds,
                    quiet_rms_ratio=quiet_rms_ratio,
                ):
                    acoustically_safe[-1] = KeepSegment(start=prev.start, end=nxt.end)
                else:
                    acoustically_safe.append(nxt)
            padded = acoustically_safe

            # Preserve audible outro after last spoken word
            if padded[-1].end < clip_dur and not _gap_is_acoustically_quiet(
                rms_frames,
                padded[-1].end,
                clip_dur,
                clip_ref_rms=clip_ref_rms,
                frame_seconds=rms_frame_seconds,
                quiet_rms_ratio=quiet_rms_ratio,
            ):
                padded[-1] = KeepSegment(start=padded[-1].start, end=clip_dur)

    # Cap extreme cut fragmentation by merging the smallest gaps first if > max_cuts segments
    while len(padded) > max_cuts:
        best_idx = min(
            range(len(padded) - 1),
            key=lambda i: padded[i + 1].start - padded[i].end,
        )
        merged = KeepSegment(start=padded[best_idx].start, end=padded[best_idx + 1].end)
        padded = [*padded[:best_idx], merged, *padded[best_idx + 2 :]]

    kept_total = sum(seg.duration for seg in padded)
    removed = round(max(0.0, clip_dur - kept_total), 3)

    # Require meaningful savings (and keep at least 35% of clip) so we never over-chop music/action
    if removed < min_total_savings or kept_total < max(1.5, clip_dur * 0.35):
        return full_span, 0.0

    return padded, removed


def remap_transcript_for_keep_segments(
    transcript: Transcript | None,
    clip_start: float,
    keep_segments: list[KeepSegment],
) -> Transcript | None:
    """Remap transcript segments & word timestamps onto the tightened post-jump-cut timeline.

    Implements `video-use` Hard Rule 5: `out_t = (word_t - seg_start) + output_offset` shifted
    back by `+clip_start` so `extract_clip_words(..., clip_start, new_clip_end)` reads exact
    zero-drift timestamps seamlessly!
    """
    if transcript is None or not transcript.segments or not keep_segments:
        return transcript

    # Precompute cumulative output offsets per kept segment
    seg_windows: list[tuple[float, float, float]] = []
    out_cursor = 0.0
    for ks in keep_segments:
        seg_windows.append((ks.start, ks.end, out_cursor))
        out_cursor += ks.duration

    def _map_rel_time(rel_t: float) -> float | None:
        for ks_s, ks_e, off in seg_windows:
            if ks_s - 0.02 <= rel_t <= ks_e + 0.02:
                clamped = max(ks_s, min(ks_e, rel_t))
                return round(clip_start + off + (clamped - ks_s), 3)
        return None

    remapped_segments: list[TranscriptSegment] = []
    for seg in transcript.segments:
        if seg.words:
            # Group surviving words per kept segment so no subtitle bridges a cut
            by_window: dict[int, list[WordTimestamp]] = {}
            for w in seg.words:
                mid_rel = ((w.start + w.end) * 0.5) - clip_start
                for w_idx, (ks_s, ks_e, off) in enumerate(seg_windows):
                    if ks_s - 0.01 <= mid_rel <= ks_e + 0.01:
                        ns = round(clip_start + off + max(0.0, (w.start - clip_start) - ks_s), 3)
                        ne = round(
                            clip_start
                            + off
                            + min(ks_e - ks_s, max(0.04, (w.end - clip_start) - ks_s)),
                            3,
                        )
                        if ne < ns:
                            ne = round(ns + 0.04, 3)
                        by_window.setdefault(w_idx, []).append(
                            WordTimestamp(start=ns, end=ne, word=w.word)
                        )
                        break

            for w_idx in sorted(by_window.keys()):
                mapped_words = by_window[w_idx]
                remapped_segments.append(
                    TranscriptSegment(
                        start=mapped_words[0].start,
                        end=max(mapped_words[-1].end, mapped_words[0].start + 0.05),
                        text=" ".join(mw.word for mw in mapped_words),
                        words=mapped_words,
                        translation_en=(
                            seg.translation_en if w_idx == min(by_window.keys()) else None
                        ),
                    )
                )
        else:
            s_mapped = _map_rel_time(max(0.0, seg.start - clip_start))
            e_mapped = _map_rel_time(max(0.0, seg.end - clip_start))
            if s_mapped is not None and e_mapped is not None and e_mapped > s_mapped:
                remapped_segments.append(
                    seg.model_copy(update={"start": s_mapped, "end": e_mapped})
                )

    return transcript.model_copy(update={"segments": remapped_segments})


def build_audio_edge_fade_clause(duration: float, *, fade_seconds: float = 0.03) -> str:
    """Return FFmpeg 30ms audio micro-fade-in/out filter preventing cut-boundary pops."""
    if duration <= fade_seconds * 2.5:
        return ""
    fade_out_start = max(0.0, duration - fade_seconds)
    return (
        f"afade=t=in:st=0:d={fade_seconds:.3f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_seconds:.3f}"
    )


def build_tight_cut_filter_parts(
    keep_segments: list[KeepSegment],
    *,
    in_v_label: str,
    in_a_label: str,
    out_v_label: str = "[v_tight]",
    out_a_label: str = "[a_tight]",
    fade_seconds: float = 0.03,
) -> list[str]:
    """Build single-pass FFmpeg video+audio trim/afade/concat filters for jump-cut pacing."""
    n = len(keep_segments)
    if n <= 1:
        seg = keep_segments[0]
        afade = build_audio_edge_fade_clause(seg.duration, fade_seconds=fade_seconds)
        afade_tail = f",{afade}" if afade else ""
        return [
            f"{in_v_label}trim=start={seg.start:.3f}:duration={seg.duration:.3f},"
            f"setpts=PTS-STARTPTS{out_v_label}",
            f"{in_a_label}aformat=sample_rates=48000:channel_layouts=stereo,"
            f"atrim=start={seg.start:.3f}:duration={seg.duration:.3f},"
            f"asetpts=PTS-STARTPTS{afade_tail}{out_a_label}",
        ]

    parts: list[str] = []
    v_splits = "".join(f"[vt_src{i}]" for i in range(n))
    a_splits = "".join(f"[at_src{i}]" for i in range(n))
    parts.append(f"{in_v_label}split={n}{v_splits}")
    parts.append(f"{in_a_label}aformat=sample_rates=48000:channel_layouts=stereo,asplit={n}{a_splits}")

    v_outs: list[str] = []
    a_outs: list[str] = []
    for i, seg in enumerate(keep_segments):
        parts.append(
            f"[vt_src{i}]trim=start={seg.start:.3f}:duration={seg.duration:.3f},"
            f"setpts=PTS-STARTPTS[vt_{i}]"
        )
        afade = build_audio_edge_fade_clause(seg.duration, fade_seconds=fade_seconds)
        afade_tail = f",{afade}" if afade else ""
        parts.append(
            f"[at_src{i}]atrim=start={seg.start:.3f}:duration={seg.duration:.3f},"
            f"asetpts=PTS-STARTPTS{afade_tail}[at_{i}]"
        )
        v_outs.append(f"[vt_{i}]")
        a_outs.append(f"[at_{i}]")

    parts.append(f"{''.join(v_outs)}concat=n={n}:v=1:a=0{out_v_label}")
    parts.append(f"{''.join(a_outs)}concat=n={n}:v=0:a=1{out_a_label}")
    return parts
