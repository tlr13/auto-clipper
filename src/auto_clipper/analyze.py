"""AI highlight & clip selection using the Google Gemini Interactions API."""

from __future__ import annotations

from auto_clipper.config import Settings
from auto_clipper.models import ClipCandidate, Transcript, VideoSource, format_timestamp
from auto_clipper.postprocess import extract_heatmap_peaks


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
        "You are an expert short-form video editor selecting viral highlight clips "
        "(YouTube Shorts, TikTok, Instagram Reels).",
        f"Select up to {max_clips} standalone clips lasting between "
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
            "2. Anchor start_seconds and end_seconds directly to the numeric timestamps "
            "provided in the transcript.\n"
            "3. Write title, hook_line, and reason in the same language as the transcript."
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
) -> list[ClipCandidate]:
    """Analyze a timestamped transcript with Gemini and return ranked clip candidates.

    Implementation notes (Phase 1):
    - Split long transcripts via `postprocess.chunk_transcript(...)`.
    - Call `client.interactions.create(...)` using `google-genai` (>= 3.5.0)
      with `settings.gemini_model` (`gemini-4-hydrogen`) and structured JSON
      output matching `ClipSelectionResponse.model_json_schema()`.
    - Run `postprocess.snap_and_pad_clip(...)` and
      `postprocess.deduplicate_and_rank_clips(...)` on merged candidates.
    """
    raise NotImplementedError("Gemini clip analysis is planned for Phase 1.")
