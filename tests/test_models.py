"""Tests for Auto Clipper domain models."""

import pytest
from pydantic import ValidationError

from auto_clipper.models import ClipCandidate, Transcript, TranscriptSegment, format_timestamp


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(75.4) == "01:15"
    assert format_timestamp(3665) == "01:01:05"


def test_transcript_renders_timestamped_text() -> None:
    transcript = Transcript(
        language="id",
        segments=[
            TranscriptSegment(start=0.0, end=4.5, text="Halo semuanya."),
            TranscriptSegment(start=5.0, end=12.0, text="Ini momen paling menarik!"),
        ],
    )
    rendered = transcript.to_timestamped_text()
    assert "[00:00 - 00:04 | 0.00s-4.50s] Halo semuanya." in rendered
    assert "[00:05 - 00:12 | 5.00s-12.00s] Ini momen paling menarik!" in rendered

    compact = transcript.to_timestamped_text(include_seconds=False)
    assert "[00:00 - 00:04] Halo semuanya." in compact


def test_clip_candidate_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        ClipCandidate(
            title="Invalid clip",
            start_seconds=30.0,
            end_seconds=20.0,
            reason="End before start",
            hook_score=7,
        )


def test_clip_candidate_overall_score_includes_heatmap_bonus() -> None:
    clip = ClipCandidate(
        title="Strong hook",
        start_seconds=10.0,
        end_seconds=40.0,
        reason="High impact",
        hook_score=8,
        retention_score=8,
        completeness_score=8,
        heatmap_score=0.9,
    )
    assert clip.overall_score == 8.9
