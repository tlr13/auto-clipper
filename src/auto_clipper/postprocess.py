"""Deterministic post-processing and pre-processing helpers for Auto Clipper.

Implements battle-tested techniques from production auto-clippers:
- YouTube Most Replayed heatmap peak extraction
- Overlapping sliding-window transcript chunking for long videos
- Word/segment boundary snapping + configurable pre/post padding
- Temporal IoU overlap deduplication & multi-signal ranking
"""

from __future__ import annotations

from auto_clipper.models import ClipCandidate, ExcitementPeak, HeatmapPoint, MomentMix, Transcript


def extract_heatmap_peaks(
    heatmap: list[HeatmapPoint],
    *,
    top_k: int = 8,
    min_value: float = 0.6,
    min_gap_seconds: float = 20.0,
) -> list[HeatmapPoint]:
    """Select well-spaced YouTube 'Most Replayed' peaks above `min_value`."""
    candidates = [pt for pt in heatmap if pt.value >= min_value]
    candidates.sort(key=lambda pt: pt.value, reverse=True)

    selected: list[HeatmapPoint] = []
    for pt in candidates:
        midpoint = (pt.start_time + pt.end_time) / 2.0
        if all(
            abs(midpoint - ((chosen.start_time + chosen.end_time) / 2.0)) >= min_gap_seconds
            for chosen in selected
        ):
            selected.append(pt)
            if len(selected) >= top_k:
                break

    selected.sort(key=lambda pt: pt.start_time)
    return selected


def compute_heatmap_overlap(
    start_seconds: float,
    end_seconds: float,
    heatmap: list[HeatmapPoint],
) -> float | None:
    """Return the maximum heatmap intensity overlapping `[start_seconds, end_seconds]`."""
    if not heatmap:
        return None
    overlapping = [
        pt.value
        for pt in heatmap
        if pt.end_time > start_seconds and pt.start_time < end_seconds
    ]
    if not overlapping:
        return 0.0
    return round(max(overlapping), 3)


def compute_excitement_overlap(
    start_seconds: float,
    end_seconds: float,
    excitement_peaks: list[ExcitementPeak],
    *,
    tolerance_seconds: float = 5.0,
) -> float | None:
    """Return max audio excitement score overlapping `[start - tol, end + tol]`."""
    if not excitement_peaks:
        return None
    tol = max(0.0, tolerance_seconds)
    overlapping = [
        pt.score
        for pt in excitement_peaks
        if (pt.end_time + tol) >= start_seconds and (pt.start_time - tol) <= end_seconds
    ]
    if not overlapping:
        return 0.0
    return round(max(overlapping), 3)


def chunk_transcript(
    transcript: Transcript,
    *,
    chunk_minutes: float = 15.0,
    overlap_minutes: float = 2.0,
) -> list[Transcript]:
    """Split long transcripts into overlapping windows aligned to segment boundaries."""
    if not transcript.segments:
        return []

    chunk_seconds = max(60.0, chunk_minutes * 60.0)
    overlap_seconds = max(0.0, min(overlap_minutes * 60.0, chunk_seconds * 0.5))
    step_seconds = chunk_seconds - overlap_seconds

    first_start = transcript.segments[0].start
    last_end = transcript.segments[-1].end
    if last_end - first_start <= chunk_seconds:
        return [transcript]

    chunks: list[Transcript] = []
    window_start = first_start
    while window_start < last_end:
        window_end = window_start + chunk_seconds
        window_segments = [
            seg
            for seg in transcript.segments
            if seg.end > window_start and seg.start < window_end
        ]
        if window_segments:
            chunks.append(Transcript(language=transcript.language, segments=window_segments))
        if window_end >= last_end:
            break
        window_start += step_seconds

    return chunks


def _collect_boundaries(transcript: Transcript) -> tuple[list[float], list[float]]:
    """Collect candidate start/end anchor timestamps (word-level preferred, segment fallback)."""
    word_starts: list[float] = []
    word_ends: list[float] = []
    for seg in transcript.segments:
        for w in seg.words:
            word_starts.append(w.start)
            word_ends.append(w.end)

    if word_starts and word_ends:
        return word_starts, word_ends

    return (
        [seg.start for seg in transcript.segments],
        [seg.end for seg in transcript.segments],
    )


def _snap_to_nearest(target: float, anchors: list[float], max_distance: float) -> float:
    if not anchors:
        return target
    nearest = min(anchors, key=lambda anchor: abs(anchor - target))
    if abs(nearest - target) <= max_distance:
        return nearest
    return target


def snap_and_pad_clip(
    candidate: ClipCandidate,
    transcript: Transcript,
    *,
    pad_start: float = 0.35,
    pad_end: float = 0.45,
    video_duration: float | None = None,
    max_snap_distance: float = 2.0,
) -> ClipCandidate:
    """Snap LLM timestamps to nearest spoken boundary and apply breathing padding."""
    starts, ends = _collect_boundaries(transcript)

    snapped_start = _snap_to_nearest(candidate.start_seconds, starts, max_snap_distance)
    snapped_end = _snap_to_nearest(candidate.end_seconds, ends, max_snap_distance)

    padded_start = max(0.0, snapped_start - max(0.0, pad_start))
    padded_end = snapped_end + max(0.0, pad_end)
    if video_duration is not None and video_duration > 0:
        padded_end = min(video_duration, padded_end)

    # Guard against degenerate snapping when a clip is extremely short
    if padded_end <= padded_start:
        padded_start = max(0.0, candidate.start_seconds)
        padded_end = (
            min(video_duration, candidate.end_seconds)
            if video_duration is not None and video_duration > 0
            else candidate.end_seconds
        )

    return candidate.model_copy(
        update={
            "start_seconds": round(padded_start, 3),
            "end_seconds": round(padded_end, 3),
        }
    )


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Calculate temporal Intersection-over-Union between two intervals."""
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if intersection == 0.0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return intersection / union if union > 0.0 else 0.0


def deduplicate_and_rank_clips(
    candidates: list[ClipCandidate],
    *,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    max_clips: int = 5,
    iou_threshold: float = 0.35,
    heatmap: list[HeatmapPoint] | None = None,
    excitement_peaks: list[ExcitementPeak] | None = None,
    moment_mix: MomentMix = "balanced",
) -> list[ClipCandidate]:
    """Filter invalid durations, attach heatmap/excitement overlap, deduplicate, and rank."""
    enriched: list[ClipCandidate] = []
    for clip in candidates:
        if clip.duration_seconds < min_duration or clip.duration_seconds > max_duration:
            continue
        updates: dict[str, float | None] = {}
        if heatmap and clip.heatmap_score is None:
            updates["heatmap_score"] = compute_heatmap_overlap(
                clip.start_seconds, clip.end_seconds, heatmap
            )
        if excitement_peaks and clip.excitement_score is None:
            updates["excitement_score"] = compute_excitement_overlap(
                clip.start_seconds, clip.end_seconds, excitement_peaks
            )
        if updates:
            clip = clip.model_copy(update=updates)
        enriched.append(clip)

    def _rank_key(c: ClipCandidate) -> tuple[float, float, int]:
        if moment_mix == "action":
            hype_boost = 0.75 * (c.heatmap_score or 0.0) + 0.65 * (c.excitement_score or 0.0)
            return (c.overall_score + hype_boost, c.heatmap_score or 0.0, c.hook_score)
        return (c.overall_score, c.heatmap_score or 0.0, c.hook_score)

    enriched.sort(key=_rank_key, reverse=True)

    chosen: list[ClipCandidate] = []
    for clip in enriched:
        if any(
            temporal_iou(
                clip.start_seconds,
                clip.end_seconds,
                existing.start_seconds,
                existing.end_seconds,
            )
            >= iou_threshold
            for existing in chosen
        ):
            continue
        chosen.append(clip)
        if len(chosen) >= max_clips:
            break

    return chosen
