"""Tests for deterministic post-processing optimizations."""

from auto_clipper.models import (
    ClipCandidate,
    ExcitementPeak,
    HeatmapPoint,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
)
from auto_clipper.postprocess import (
    chunk_transcript,
    compute_excitement_overlap,
    compute_heatmap_overlap,
    deduplicate_and_rank_clips,
    extract_heatmap_peaks,
    snap_and_pad_clip,
    temporal_iou,
)


def test_extract_heatmap_peaks_returns_spaced_top_peaks() -> None:
    heatmap = [
        HeatmapPoint(start_time=0, end_time=10, value=0.2),
        HeatmapPoint(start_time=30, end_time=40, value=0.92),
        HeatmapPoint(start_time=35, end_time=45, value=0.85),  # too close to 30-40
        HeatmapPoint(start_time=120, end_time=130, value=0.78),
    ]
    peaks = extract_heatmap_peaks(heatmap, top_k=5, min_value=0.6, min_gap_seconds=20.0)
    assert len(peaks) == 2
    assert peaks[0].start_time == 30
    assert peaks[1].start_time == 120


def test_snap_and_pad_clip_uses_word_boundaries_and_clamps() -> None:
    transcript = Transcript(
        segments=[
            TranscriptSegment(
                start=10.0,
                end=45.0,
                text="Hook kuat lalu penutup rapi.",
                words=[
                    WordTimestamp(start=10.2, end=10.6, word="Hook"),
                    WordTimestamp(start=44.1, end=44.8, word="rapi."),
                ],
            )
        ]
    )
    raw = ClipCandidate(
        title="Test",
        start_seconds=10.5,
        end_seconds=44.5,
        reason="Strong hook",
        hook_score=9,
    )
    snapped = snap_and_pad_clip(
        raw,
        transcript,
        pad_start=0.35,
        pad_end=0.45,
        video_duration=45.0,
    )
    assert snapped.start_seconds == 9.85  # 10.2 - 0.35
    assert snapped.end_seconds == 45.0  # min(45.0, 44.8 + 0.45)


def test_chunk_transcript_creates_overlapping_windows() -> None:
    segments = [
        TranscriptSegment(start=i * 60.0, end=(i + 1) * 60.0, text=f"Minute {i}")
        for i in range(30)
    ]
    chunks = chunk_transcript(
        Transcript(segments=segments),
        chunk_minutes=15.0,
        overlap_minutes=2.0,
    )
    assert len(chunks) == 3
    # Chunk 2 starts at minute 13 (15 - 2 overlap)
    assert chunks[1].segments[0].start == 13 * 60.0


def test_deduplicate_and_rank_clips_prefers_higher_overall_score() -> None:
    heatmap = [HeatmapPoint(start_time=20.0, end_time=45.0, value=0.9)]
    weak_overlap = ClipCandidate(
        title="Weak",
        start_seconds=15.0,
        end_seconds=45.0,
        reason="Okay",
        hook_score=6,
        retention_score=6,
        completeness_score=6,
    )
    strong_overlap = ClipCandidate(
        title="Strong",
        start_seconds=18.0,
        end_seconds=48.0,
        reason="Great hook",
        hook_score=9,
        retention_score=8,
        completeness_score=9,
    )
    too_short = ClipCandidate(
        title="Too short",
        start_seconds=100.0,
        end_seconds=105.0,
        reason="Short",
        hook_score=10,
    )
    ranked = deduplicate_and_rank_clips(
        [weak_overlap, strong_overlap, too_short],
        min_duration=15.0,
        max_duration=60.0,
        max_clips=5,
        heatmap=heatmap,
    )
    assert len(ranked) == 1
    assert ranked[0].title == "Strong"
    assert ranked[0].heatmap_score == 0.9
    assert compute_heatmap_overlap(18.0, 48.0, heatmap) == 0.9
    assert temporal_iou(15.0, 45.0, 18.0, 48.0) > 0.35


def test_excitement_overlap_tolerance_and_action_mode_ranking() -> None:
    peaks = [ExcitementPeak(start_time=4303.0, end_time=4304.0, score=0.85)]
    # Clip starts 1.3s after peak -> caught by +/-5s tolerance
    assert compute_excitement_overlap(4305.3, 4356.0, peaks) == 0.85

    outro = ClipCandidate(
        title="Outro",
        start_seconds=4900.0,
        end_seconds=4940.0,
        reason="Outro",
        hook_score=9,
        retention_score=9,
        completeness_score=9,
        heatmap_score=0.2,
    )
    hype = ClipCandidate(
        title="Hype Moment",
        start_seconds=4305.3,
        end_seconds=4350.0,
        reason="Scream + replay",
        hook_score=9,
        retention_score=8,
        completeness_score=9,
        heatmap_score=0.95,
    )
    ranked = deduplicate_and_rank_clips(
        [outro, hype],
        excitement_peaks=peaks,
        moment_mix="action",
    )
    assert ranked[0].title == "Hype Moment"
    assert ranked[0].excitement_score == 0.85
