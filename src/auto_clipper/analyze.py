"""AI highlight & clip selection using the Google Gemini Interactions API."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.models import ClipCandidate, Transcript, VideoSource, format_timestamp
from auto_clipper.postprocess import chunk_transcript, extract_heatmap_peaks

ProgressCallback = Callable[[str], None]

SYSTEM_INSTRUCTION = (
    "You are a senior short-form viral video editor for YouTube Shorts, TikTok, and "
    "Instagram Reels. You select self-contained, high-retention highlight clips with "
    "strong opening hooks and clean endings. Always anchor timestamps accurately to the "
    "numeric second timestamps in the transcript and return strictly valid JSON matching "
    "the requested schema."
)


class LLMClipItem(BaseModel):
    """Minimal schema generated directly by Gemini (excludes local UI/heatmap state)."""

    title: str = Field(..., description="Short, catchy clip title in the video's language.")
    hook_line: str = Field(
        ...,
        description="Punchy opening line or hook spoken in the first 3 seconds of the clip.",
    )
    start_seconds: float = Field(..., ge=0.0, description="Exact start timestamp in seconds.")
    end_seconds: float = Field(..., gt=0.0, description="Exact end timestamp in seconds.")
    reason: str = Field(
        ...,
        description="Concise explanation of why this clip has high viral/retention potential.",
    )
    hook_score: int = Field(..., ge=1, le=10, description="First-3-second hook strength (1-10).")
    retention_score: int = Field(
        ..., ge=1, le=10, description="Mid-clip pacing and clarity score (1-10)."
    )
    completeness_score: int = Field(
        ..., ge=1, le=10, description="Standalone story/payoff completeness score (1-10)."
    )


class LLMClipSelectionResponse(BaseModel):
    """Structured JSON envelope returned by Gemini Interactions API."""

    clips: list[LLMClipItem] = Field(default_factory=list)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _strip_json_fences(raw_text: str) -> str:
    """Remove accidental markdown ```json fences if a model ever wraps JSON output."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return fence_match.group(1).strip() if fence_match else text


def _filter_source_for_window(
    video_source: VideoSource | None,
    window_start: float,
    window_end: float,
) -> VideoSource | None:
    """Keep only chapters and heatmap points overlapping the active transcript chunk."""
    if video_source is None:
        return None
    chapters = [
        ch
        for ch in video_source.chapters
        if ch.end_time > window_start and ch.start_time < window_end
    ]
    heatmap = [
        pt
        for pt in video_source.heatmap
        if pt.end_time > window_start and pt.start_time < window_end
    ]
    return video_source.model_copy(update={"chapters": chapters, "heatmap": heatmap})


def build_analysis_prompt(
    transcript: Transcript,
    *,
    video_source: VideoSource | None = None,
    min_duration_seconds: int = 15,
    max_duration_seconds: int = 60,
    max_clips: int = 5,
) -> str:
    """Build a multi-signal highlight discovery prompt for Gemini."""
    sections: list[str] = [
        f"Select up to {max_clips} standalone viral highlight clips lasting between "
        f"{min_duration_seconds} and {max_duration_seconds} seconds.",
        (
            "Scoring rubric (1-10 each):\n"
            "- hook_score: Strength of the first 3 seconds (curiosity, bold claim, emotion).\n"
            "- retention_score: Tight pacing and clarity without rambling or dead setup.\n"
            "- completeness_score: Clear beginning, payoff/insight, and clean ending sentence."
        ),
        (
            "Rules:\n"
            "1. Start immediately on a strong hook, never on filler or mid-sentence.\n"
            "2. Anchor start_seconds and end_seconds directly to the numeric second timestamps "
            "(e.g. 12.40s-16.80s) provided in the transcript.\n"
            "3. Ensure end_seconds > start_seconds and every clip ends on a complete thought.\n"
            "4. Write title, hook_line, and reason in the same language as the transcript."
        ),
    ]

    if video_source is not None:
        sections.append(f"Video title: {video_source.title}")

        if video_source.chapters:
            chapter_lines = "\n".join(
                f"- [{format_timestamp(ch.start_time)} - {format_timestamp(ch.end_time)}] "
                f"{ch.title}"
                for ch in video_source.chapters
            )
            sections.append(f"Chapters:\n{chapter_lines}")

        peaks = extract_heatmap_peaks(video_source.heatmap)
        if peaks:
            peak_lines = "\n".join(
                f"- {format_timestamp(pt.start_time)}-{format_timestamp(pt.end_time)} "
                f"({pt.start_time:.1f}s-{pt.end_time:.1f}s, intensity={pt.value:.2f})"
                for pt in peaks
            )
            sections.append(
                "YouTube 'Most Replayed' audience peaks (strong engagement hints, "
                "not mandatory if purely sponsor/intro):\n" + peak_lines
            )

    sections.append("Timestamped transcript:\n" + transcript.to_timestamped_text())
    return "\n\n".join(sections)


def select_clips(
    transcript: Transcript,
    settings: Settings,
    *,
    video_source: VideoSource | None = None,
    max_clips: int | None = None,
    min_duration_seconds: int | None = None,
    max_duration_seconds: int | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[ClipCandidate]:
    """Analyze a timestamped transcript with Gemini Interactions API and return candidates."""
    if not transcript.segments:
        return []

    target_max = max_clips or settings.default_max_clips
    min_dur = min_duration_seconds or settings.default_min_clip_seconds
    max_dur = max_duration_seconds or settings.default_max_clip_seconds

    genai_client = client
    if genai_client is None:
        if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env` and set your key."
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "google-genai is not installed. Run `pip install -e .[dev]` in your venv."
            ) from exc
        genai_client = genai.Client(api_key=settings.gemini_api_key)

    chunks = chunk_transcript(
        transcript,
        chunk_minutes=settings.transcript_chunk_minutes,
        overlap_minutes=settings.transcript_chunk_overlap_minutes,
    )
    schema = LLMClipSelectionResponse.model_json_schema()

    candidates: list[ClipCandidate] = []
    for idx, chunk in enumerate(chunks, start=1):
        window_start = chunk.segments[0].start
        window_end = chunk.segments[-1].end
        window_source = _filter_source_for_window(video_source, window_start, window_end)

        _notify(
            progress_callback,
            f"Menganalisis segmen {idx}/{len(chunks)} "
            f"({format_timestamp(window_start)} - {format_timestamp(window_end)}) "
            f"dengan {settings.gemini_model}...",
        )
        prompt = build_analysis_prompt(
            chunk,
            video_source=window_source,
            min_duration_seconds=min_dur,
            max_duration_seconds=max_dur,
            max_clips=target_max,
        )

        interaction = genai_client.interactions.create(
            model=settings.gemini_model,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
        )
        raw_output = getattr(interaction, "output_text", None) or ""
        if not raw_output.strip():
            continue

        parsed = LLMClipSelectionResponse.model_validate_json(_strip_json_fences(raw_output))
        for item in parsed.clips:
            if item.end_seconds <= item.start_seconds:
                continue
            candidates.append(
                ClipCandidate(
                    title=item.title.strip(),
                    hook_line=item.hook_line.strip(),
                    start_seconds=round(item.start_seconds, 3),
                    end_seconds=round(item.end_seconds, 3),
                    reason=item.reason.strip(),
                    hook_score=item.hook_score,
                    retention_score=item.retention_score,
                    completeness_score=item.completeness_score,
                )
            )

    _notify(
        progress_callback,
        f"Gemini selesai menganalisis ({len(candidates)} kandidat mentah ditemukan).",
    )
    return candidates
