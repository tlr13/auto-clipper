"""Typed domain models shared across the Auto Clipper pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["youtube", "local"]


def format_timestamp(seconds: float) -> str:
    """Format seconds into `MM:SS` or `HH:MM:SS`."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class Chapter(BaseModel):
    """A video chapter extracted from source metadata (e.g., YouTube)."""

    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    title: str


class HeatmapPoint(BaseModel):
    """A normalized audience replay intensity point (YouTube Most Replayed)."""

    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    value: float = Field(..., ge=0.0, le=1.0)


class VideoSource(BaseModel):
    """Represents an ingested source video and optional multi-signal metadata."""

    source_type: SourceType
    original_input: str
    local_path: Path
    title: str
    video_id: str | None = None
    duration_seconds: float | None = None
    chapters: list[Chapter] = Field(default_factory=list)
    heatmap: list[HeatmapPoint] = Field(default_factory=list)


class WordTimestamp(BaseModel):
    """Word-level timing emitted by faster-whisper (`word_timestamps=True`)."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    word: str

    @model_validator(mode="after")
    def validate_range(self) -> WordTimestamp:
        if self.end < self.start:
            raise ValueError("Word end time must be greater than or equal to start time.")
        return self


class TranscriptSegment(BaseModel):
    """A single timestamped transcript segment with optional word-level timings."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_range(self) -> TranscriptSegment:
        if self.end < self.start:
            raise ValueError("Segment end time must be greater than or equal to start time.")
        return self


class Transcript(BaseModel):
    """Full timestamped transcript for a video."""

    language: str = "auto"
    segments: list[TranscriptSegment] = Field(default_factory=list)

    def to_timestamped_text(self, *, include_seconds: bool = True) -> str:
        """Render transcript lines with timestamps for accurate LLM anchoring."""
        lines: list[str] = []
        for seg in self.segments:
            cleaned = seg.text.strip()
            if not cleaned:
                continue
            ts_label = f"{format_timestamp(seg.start)} - {format_timestamp(seg.end)}"
            if include_seconds:
                lines.append(f"[{ts_label} | {seg.start:.2f}s-{seg.end:.2f}s] {cleaned}")
            else:
                lines.append(f"[{ts_label}] {cleaned}")
        return "\n".join(lines)


class ClipCandidate(BaseModel):
    """A candidate highlight clip proposed by the AI analyzer."""

    title: str = Field(..., description="Short, catchy clip title.")
    hook_line: str = Field(
        default="",
        description="Opening hook line or punchy takeaway in the first 3 seconds.",
    )
    start_seconds: float = Field(..., ge=0.0, description="Clip start timestamp in seconds.")
    end_seconds: float = Field(..., gt=0.0, description="Clip end timestamp in seconds.")
    reason: str = Field(..., description="Why this segment is engaging or valuable.")
    hook_score: int = Field(..., ge=1, le=10, description="Opening hook strength (1-10).")
    retention_score: int = Field(
        default=7,
        ge=1,
        le=10,
        description="Pacing & mid-clip retention quality (1-10).",
    )
    completeness_score: int = Field(
        default=7,
        ge=1,
        le=10,
        description="Standalone story/payoff completeness (1-10).",
    )
    heatmap_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional YouTube Most Replayed overlap score (0.0-1.0).",
    )
    selected: bool = Field(
        default=True,
        description="Whether this candidate is approved for FFmpeg rendering.",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> ClipCandidate:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Clip end_seconds must be strictly greater than start_seconds.")
        return self

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def overall_score(self) -> float:
        """Weighted editorial score plus optional audience replay bonus (max 10.0)."""
        base = (
            0.45 * self.hook_score
            + 0.30 * self.retention_score
            + 0.25 * self.completeness_score
        )
        bonus = self.heatmap_score if self.heatmap_score is not None else 0.0
        return round(min(10.0, base + bonus), 2)


class ClipSelectionResponse(BaseModel):
    """Structured response schema returned by Gemini clip analysis."""

    clips: list[ClipCandidate] = Field(default_factory=list)


class ClipManifest(BaseModel):
    """Reviewable Stage 1 artifact decoupled from heavy FFmpeg rendering."""

    source: VideoSource
    transcript_path: Path
    candidates: list[ClipCandidate] = Field(default_factory=list)


class RenderedClip(BaseModel):
    """A cut video clip saved on disk."""

    candidate: ClipCandidate
    output_path: Path
    duration_seconds: float


class PipelineResult(BaseModel):
    """End-to-end result for a single Auto Clipper job."""

    source: VideoSource
    transcript_path: Path
    manifest_path: Path | None = None
    clips: list[RenderedClip] = Field(default_factory=list)
