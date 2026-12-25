"""AI highlight selection & 2-pass refinement (Gemini Interactions API + Multi-Provider LLM)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.llm import (
    EXTRA_FALLBACK_MODELS,
    build_gemini_client,
    create_gemini_interaction_with_fallback,
    generate_structured_json,
    is_transient_api_error,
    strip_json_fences,
)
from auto_clipper.models import (
    ClipCandidate,
    MomentMix,
    Transcript,
    VideoSource,
    format_timestamp,
)
from auto_clipper.postprocess import chunk_transcript, extract_heatmap_peaks
from auto_clipper.social import sanitize_platform_safe_text

ProgressCallback = Callable[[str], None]

# Backwards-compatible aliases used by existing modules/tests
_is_transient_api_error = is_transient_api_error
_create_interaction_with_fallback = create_gemini_interaction_with_fallback
_strip_json_fences = strip_json_fences

SYSTEM_INSTRUCTION = (
    "You are a senior short-form viral video editor for YouTube Shorts, TikTok, and "
    "Instagram Reels. You select self-contained, high-retention highlight clips with "
    "strong opening hooks and clean endings. Always keep clip titles and hook lines "
    "strictly platform-safe and advertiser/FYP-friendly (avoid moderation-trigger words "
    "such as weapons/military terms, violence, slurs, profanity, or demeaning labels). "
    "Always anchor timestamps accurately to the numeric second timestamps in the transcript "
    "and return strictly valid JSON matching the requested schema."
)

GLOBAL_RANK_SYSTEM_INSTRUCTION = (
    "You are the head short-form video editor making the final selection across all "
    "candidate highlight clips from a single video. Pick the strongest, most diverse "
    "standalone clips and drop weak, repetitive, or greeting-only clips. Return strictly "
    "valid JSON matching the schema."
)

BOUNDARY_POLISH_SYSTEM_INSTRUCTION = (
    "You are a finishing editor refining the exact starting and ending transcript line "
    "of short-form clips so every clip opens directly on a punchy hook (never mid-sentence "
    "or on a weak connector like 'but'/'because'/'tapi'/'karena'/'jadi') and ends cleanly "
    "right after the payoff or punchline. Return strictly valid JSON matching the schema."
)


class LLMClipItem(BaseModel):
    """Minimal schema generated directly by the LLM (excludes local UI/heatmap state)."""

    title: str = Field(
        ...,
        description=(
            "Ultra-punchy, mobile-banner-friendly clip title (4-9 words, <= 52 chars, no emojis) "
            "in the video's language."
        ),
    )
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
    """Structured JSON envelope returned by Pass 1 clip selection."""

    clips: list[LLMClipItem] = Field(default_factory=list)


class _GlobalRankItem(BaseModel):
    id: int = Field(..., ge=1, description="1-based candidate ID from the prompt.")
    score: int = Field(..., ge=1, le=100, description="Editorial priority score 1-100.")


class _GlobalRankResponse(BaseModel):
    selected: list[_GlobalRankItem] = Field(default_factory=list)


class _BoundaryPolishItem(BaseModel):
    id: int = Field(..., ge=1, description="1-based clip ID from the prompt.")
    first_line: int = Field(..., ge=0, description="Chosen starting transcript line index.")
    last_line: int = Field(..., ge=0, description="Chosen ending transcript line index.")


class _BoundaryPolishResponse(BaseModel):
    polished: list[_BoundaryPolishItem] = Field(default_factory=list)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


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
    excitement_peaks = [
        pt
        for pt in video_source.excitement_peaks
        if pt.end_time > window_start and pt.start_time < window_end
    ]
    return video_source.model_copy(
        update={
            "chapters": chapters,
            "heatmap": heatmap,
            "excitement_peaks": excitement_peaks,
        }
    )


_MOMENT_MIX_GUIDANCE: dict[MomentMix, str] = {
    "action": (
        "Curation mode: ACTION / STREAMER HYPE. Strongly prioritize explosive reactions, "
        "shouts, jumpscares, hilarious chaos, dramatic turnarounds, and moments overlapping "
        "audio excitement spikes or YouTube Most Replayed peaks."
    ),
    "dialogue": (
        "Curation mode: DIALOGUE / PODCAST / STORY. Strongly prioritize compelling storytelling, "
        "sharp arguments, counter-intuitive insights, humor/punchlines, and self-contained "
        "explanations with a crisp opening hook."
    ),
    "balanced": (
        "Curation mode: BALANCED. Blend high-energy emotional/hype moments with strong "
        "storytelling, punchlines, and standalone insights."
    ),
}


def build_analysis_prompt(
    transcript: Transcript,
    *,
    video_source: VideoSource | None = None,
    moment_mix: MomentMix = "balanced",
    min_duration_seconds: int = 15,
    max_duration_seconds: int = 60,
    max_clips: int = 5,
    focus_prompt: str = "",
) -> str:
    """Build a multi-signal highlight discovery prompt."""
    sections: list[str] = [
        f"Select up to {max_clips} standalone viral highlight clips lasting between "
        f"{min_duration_seconds} and {max_duration_seconds} seconds.",
        _MOMENT_MIX_GUIDANCE.get(moment_mix, _MOMENT_MIX_GUIDANCE["balanced"]),
    ]
    cleaned_focus = focus_prompt.strip()
    if cleaned_focus:
        sections.append(
            f"USER PRIORITY FOCUS: Strongly prioritize moments matching this request: "
            f'"{cleaned_focus}".'
        )
    sections.extend(
        [
            (
                "Scoring rubric (1-10 each):\n"
                "- hook_score: Strength of the first 3 seconds (curiosity, bold claim, emotion).\n"
                "- retention_score: Tight pacing and clarity without rambling or dead setup.\n"
                "- completeness_score: Clear beginning, payoff/insight, and clean ending sentence."
            ),
            (
                "Rules:\n"
                "1. Start immediately on a strong hook, never on filler or mid-sentence.\n"
                "2. Anchor start_seconds and end_seconds directly to the numeric second "
                "timestamps (e.g. 12.40s-16.80s) provided in the transcript.\n"
                "3. Ensure end_seconds > start_seconds and every clip ends on a complete thought.\n"
                "4. Write title, hook_line, and reason in the same language as the transcript.\n"
                "5. Avoid first-person pronouns ('I', 'me', 'my', 'saya', 'aku') in `title`; "
                "frame titles objectively or by the speaker's name/role.\n"
                "6. Keep `title` and `hook_line` 100% platform-safe for TikTok/YouTube/Reels "
                "automated moderation: avoid weapons/military/explosive/violence words ('tank', "
                "'gun', 'bomb', 'explosion', 'kill', 'murder', 'blood', 'senjata', 'bom', "
                "'bunuh'), drugs/gambling/self-harm terms, profanity, and demeaning labels "
                "('unhinged', 'psycho', 'idiot', 'sinting', 'goblok')—paraphrase safely into "
                "vivid, engaging wording."
            ),
        ]
    )

    if video_source is not None:
        sections.append(f"Video title: {video_source.title}")
        if video_source.channel_name and video_source.channel_name.strip():
            creator = video_source.channel_name.strip()
            sections.append(
                f"Streamer / Creator: {creator}\n"
                f"Creator naming rule: Naturally include the streamer/creator name '{creator}' "
                "in `title` (and `hook_line` where natural) for instant viewer recognition "
                "(e.g. 'xQc Spent $2,604...' or 'Windah Nekat...'), while keeping titles crisp "
                "(4-9 words, <= 52 chars) and avoiding first-person pronouns."
            )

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

        if video_source.excitement_peaks:
            excite_lines = "\n".join(
                f"- {format_timestamp(pt.start_time)} ({pt.start_time:.1f}s, "
                f"excitement={pt.score:.2f}, jump=+{pt.loudness_jump_db:.1f}dB)"
                for pt in video_source.excitement_peaks
            )
            sections.append(
                "Audio excitement spikes (sudden loudness jumps & raised voice 2-4 kHz — "
                "great indicator of shouts, laughter, or hype reactions):\n" + excite_lines
            )

    sections.append("Timestamped transcript:\n" + transcript.to_timestamped_text())
    return "\n\n".join(sections)


def select_clips(
    transcript: Transcript,
    settings: Settings,
    *,
    video_source: VideoSource | None = None,
    moment_mix: MomentMix | None = None,
    max_clips: int | None = None,
    min_duration_seconds: int | None = None,
    max_duration_seconds: int | None = None,
    focus_prompt: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 2.0,
) -> list[ClipCandidate]:
    """Pass 1: Analyze a timestamped transcript in sliding windows and return raw candidates."""
    if not transcript.segments:
        return []

    target_max = max_clips or settings.default_max_clips
    min_dur = min_duration_seconds or settings.default_min_clip_seconds
    max_dur = max_duration_seconds or settings.default_max_clip_seconds
    active_mix: MomentMix = moment_mix or (
        settings.default_moment_mix  # type: ignore[assignment]
        if settings.default_moment_mix in {"balanced", "action", "dialogue"}
        else "balanced"
    )

    genai_client = client
    if genai_client is None and settings.llm_provider == "gemini":
        genai_client = build_gemini_client(settings)

    chunks = chunk_transcript(
        transcript,
        chunk_minutes=settings.transcript_chunk_minutes,
        overlap_minutes=settings.transcript_chunk_overlap_minutes,
    )
    schema = LLMClipSelectionResponse.model_json_schema()

    candidates: list[ClipCandidate] = []
    active_model = (
        settings.gemini_model
        if (genai_client is not None or settings.llm_provider == "gemini")
        else (settings.openai_model or "")
    )
    provider_label = (
        "Gemini"
        if (genai_client is not None or settings.llm_provider == "gemini")
        else settings.llm_provider
    )

    for idx, chunk in enumerate(chunks, start=1):
        window_start = chunk.segments[0].start
        window_end = chunk.segments[-1].end
        window_source = _filter_source_for_window(video_source, window_start, window_end)

        _notify(
            progress_callback,
            f"Menganalisis segmen {idx}/{len(chunks)} "
            f"({format_timestamp(window_start)} - {format_timestamp(window_end)}) "
            f"dengan {active_model or provider_label}...",
        )
        prompt = build_analysis_prompt(
            chunk,
            video_source=window_source,
            moment_mix=active_mix,
            min_duration_seconds=min_dur,
            max_duration_seconds=max_dur,
            max_clips=target_max,
            focus_prompt=focus_prompt,
        )

        clean_json, active_model = generate_structured_json(
            settings=settings,
            prompt=prompt,
            schema=schema,
            system_instruction=SYSTEM_INSTRUCTION,
            active_model=active_model or None,
            client=genai_client,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        if not clean_json.strip():
            continue

        parsed = LLMClipSelectionResponse.model_validate_json(clean_json)
        for item in parsed.clips:
            if item.end_seconds <= item.start_seconds:
                continue
            clip_title = item.title.strip()
            clip_hook = item.hook_line.strip()
            if settings.safe_social_captions:
                clip_title = sanitize_platform_safe_text(clip_title)
                clip_hook = sanitize_platform_safe_text(clip_hook)
            candidates.append(
                ClipCandidate(
                    title=clip_title,
                    hook_line=clip_hook,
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
        f"{provider_label} selesai menganalisis ({len(candidates)} kandidat mentah ditemukan).",
    )
    return candidates


def global_rank_clips(
    candidates: list[ClipCandidate],
    settings: Settings,
    *,
    max_clips: int,
    moment_mix: MomentMix = "balanced",
    focus_prompt: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 2.0,
) -> list[ClipCandidate]:
    """Pass 2A: Compare all candidates globally to pick the strongest, most diverse set.

    Safe-by-construction: invalid responses or API errors fall back to the input list.
    """
    if len(candidates) <= 1:
        return candidates

    limit = max(1, min(max_clips, len(candidates)))
    lines: list[str] = []
    for idx, clip in enumerate(candidates, start=1):
        lines.append(
            f"ID {idx}: [{format_timestamp(clip.start_seconds)}-"
            f"{format_timestamp(clip.end_seconds)} | {clip.duration_seconds:.0f}s] "
            f"Title: {clip.title} | Hook: {clip.hook_line or '-'} | "
            f"Score: {clip.overall_score}/10 | Why: {clip.reason}"
        )

    focus_line = (
        f'- Priority focus requested by user: "{focus_prompt.strip()}".\n'
        if focus_prompt.strip()
        else ""
    )
    prompt = (
        f"Pick up to {limit} clips from the candidates below that will perform best as "
        f"standalone short-form videos, ranked strongest first.\n"
        f"{_MOMENT_MIX_GUIDANCE.get(moment_mix, _MOMENT_MIX_GUIDANCE['balanced'])}\n"
        f"{focus_line}"
        "- Prefer a punchy opening hook, one complete story/payoff, and clean ending.\n"
        "- Avoid selecting two clips that repeat the same point or reaction.\n"
        "- Drop clips that open on greetings/intros or end mid-thought.\n\n"
        "Candidates:\n" + "\n".join(lines)
    )

    _notify(
        progress_callback,
        f"Pass 2A (Global Rank): membandingkan {len(candidates)} kandidat lintas video...",
    )
    try:
        clean_json, _ = generate_structured_json(
            settings=settings,
            prompt=prompt,
            schema=_GlobalRankResponse.model_json_schema(),
            system_instruction=GLOBAL_RANK_SYSTEM_INSTRUCTION,
            client=client,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        if not clean_json.strip():
            return candidates
        parsed = _GlobalRankResponse.model_validate_json(clean_json)
    except Exception:
        return candidates

    ranked: list[ClipCandidate] = []
    seen: set[int] = set()
    for item in sorted(parsed.selected, key=lambda x: x.score, reverse=True):
        zero_idx = item.id - 1
        if 0 <= zero_idx < len(candidates) and zero_idx not in seen:
            seen.add(zero_idx)
            ranked.append(candidates[zero_idx])
        if len(ranked) >= limit:
            break

    return ranked if ranked else candidates


def _find_clip_segment_span(
    clip: ClipCandidate,
    transcript: Transcript,
) -> tuple[int, int] | None:
    """Return `(first_seg_idx, last_seg_idx)` overlapping `[start_seconds, end_seconds]`."""
    indices = [
        idx
        for idx, seg in enumerate(transcript.segments)
        if seg.end > clip.start_seconds and seg.start < clip.end_seconds
    ]
    if not indices:
        return None
    return indices[0], indices[-1]


def polish_clip_boundaries(
    candidates: list[ClipCandidate],
    transcript: Transcript,
    settings: Settings,
    *,
    min_duration_seconds: float = 15.0,
    max_duration_seconds: float = 60.0,
    context_lines: int = 3,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 2.0,
) -> list[ClipCandidate]:
    """Pass 2B: Refine first/last transcript line of each clip using `[BEFORE]`/`[AFTER]` context.

    Safe-by-construction: out-of-range indices, duration violations, or API errors are ignored.
    """
    if not candidates or len(transcript.segments) < 3:
        return candidates

    blocks: list[str] = []
    valid_windows: dict[int, tuple[int, int]] = {}
    total_segs = len(transcript.segments)

    for idx, clip in enumerate(candidates, start=1):
        span = _find_clip_segment_span(clip, transcript)
        if span is None:
            continue
        first_idx, last_idx = span
        win_start = max(0, first_idx - context_lines)
        win_end = min(total_segs - 1, last_idx + context_lines)
        valid_windows[idx] = (win_start, win_end)

        seg_lines: list[str] = [
            f"Clip ID {idx} — '{clip.title}' "
            f"(current first_line={first_idx}, last_line={last_idx}):"
        ]
        for seg_i in range(win_start, win_end + 1):
            seg = transcript.segments[seg_i]
            if seg_i < first_idx:
                tag = "[BEFORE]"
            elif seg_i > last_idx:
                tag = "[AFTER] "
            else:
                tag = "[CLIP]  "
            seg_lines.append(
                f"  {seg_i}: {tag} ({seg.start:.2f}s-{seg.end:.2f}s) {seg.text.strip()}"
            )
        blocks.append("\n".join(seg_lines))

    if not blocks:
        return candidates

    prompt = (
        f"Check the exact starting (`first_line`) and ending (`last_line`) transcript line "
        f"for {len(blocks)} short clips.\n"
        "- OPENING: if the clip starts mid-sentence, on a weak connector "
        "('tapi', 'karena', 'jadi', 'but', 'because', 'so'), or right after a 1-2 line setup/hook "
        "in [BEFORE], adjust `first_line`. Never include unrelated small talk.\n"
        "- ENDING: if the clip stops on a question answered in [AFTER], on filler ('Oke.', 'So.'), "
        "or right before the payoff/punchline, move `last_line` later until the point lands.\n"
        f"- Keep each clip between {min_duration_seconds:.0f} and {max_duration_seconds:.0f} "
        "seconds and ONLY use line numbers shown for that clip.\n\n"
        + "\n\n".join(blocks)
    )

    _notify(
        progress_callback,
        f"Pass 2B (Boundary Polish): memoles kalimat pembuka & penutup {len(blocks)} klip...",
    )
    try:
        clean_json, _ = generate_structured_json(
            settings=settings,
            prompt=prompt,
            schema=_BoundaryPolishResponse.model_json_schema(),
            system_instruction=BOUNDARY_POLISH_SYSTEM_INSTRUCTION,
            client=client,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        if not clean_json.strip():
            return candidates
        parsed = _BoundaryPolishResponse.model_validate_json(clean_json)
    except Exception:
        return candidates

    updated = list(candidates)
    adjusted_count = 0
    for item in parsed.polished:
        if item.id not in valid_windows:
            continue
        win_start, win_end = valid_windows[item.id]
        if not (win_start <= item.first_line <= item.last_line <= win_end):
            continue
        new_start = transcript.segments[item.first_line].start
        new_end = transcript.segments[item.last_line].end
        new_dur = new_end - new_start
        if new_dur < min_duration_seconds or new_dur > max_duration_seconds:
            continue
        orig = updated[item.id - 1]
        if abs(new_start - orig.start_seconds) > 0.05 or abs(new_end - orig.end_seconds) > 0.05:
            adjusted_count += 1
            updated[item.id - 1] = orig.model_copy(
                update={
                    "start_seconds": round(new_start, 3),
                    "end_seconds": round(new_end, 3),
                }
            )

    if adjusted_count > 0:
        _notify(
            progress_callback,
            f"Boundary Polish menyempurnakan batas kalimat pada {adjusted_count} klip.",
        )
    return updated


def refine_clips(
    candidates: list[ClipCandidate],
    transcript: Transcript,
    settings: Settings,
    *,
    max_clips: int,
    min_duration_seconds: float,
    max_duration_seconds: float,
    moment_mix: MomentMix = "balanced",
    focus_prompt: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    retry_delay_seconds: float = 2.0,
) -> list[ClipCandidate]:
    """Run Pass 2A (Global Rank) + Pass 2B (Boundary Polish) safely over Pass 1 candidates."""
    if not candidates:
        return []
    ranked = global_rank_clips(
        candidates,
        settings,
        max_clips=max_clips,
        moment_mix=moment_mix,
        focus_prompt=focus_prompt,
        client=client,
        progress_callback=progress_callback,
        retry_delay_seconds=retry_delay_seconds,
    )
    return polish_clip_boundaries(
        ranked,
        transcript,
        settings,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
        client=client,
        progress_callback=progress_callback,
        retry_delay_seconds=retry_delay_seconds,
    )


_LOCAL_HOOK_WORDS = frozenset(
    {
        "wait",
        "no",
        "what",
        "whoa",
        "omg",
        "bro",
        "crazy",
        "secret",
        "never",
        "always",
        "stop",
        "truth",
        "mistake",
        "why",
        "how",
        "tunggu",
        "gila",
        "parah",
        "kenapa",
        "rahasia",
        "ternyata",
        "serius",
        "kaget",
        "waduh",
        "astaga",
        "anjir",
    }
)


def _window_iou(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    if inter <= 0.0:
        return 0.0
    union = max(0.001, (a_e - a_s) + (b_e - b_s) - inter)
    return inter / union


def select_clips_local_heuristic(
    transcript: Transcript,
    *,
    video_source: VideoSource | None = None,
    moment_mix: MomentMix = "balanced",
    min_duration_seconds: int = 15,
    max_duration_seconds: int = 60,
    max_clips: int = 5,
    focus_prompt: str = "",
    progress_callback: ProgressCallback | None = None,
) -> list[ClipCandidate]:
    """Select highlight clips 100% locally (0 LLM tokens / no API key) via audio & text cues."""
    if not transcript.segments:
        return []

    target_dur = min(float(max_duration_seconds), max(float(min_duration_seconds), 38.0))
    focus_tokens = {
        tok.lower().strip(".,!?\"'()[]")
        for tok in focus_prompt.split()
        if len(tok.strip(".,!?\"'()[]")) >= 3
    }
    excitement_peaks = video_source.excitement_peaks if video_source else []
    heatmap_pts = video_source.heatmap if video_source else []
    creator = (video_source.channel_name or "").strip() if video_source else ""

    segs = transcript.segments
    scored_windows: list[tuple[float, int, int, float, float, float]] = []
    for i in range(len(segs)):
        start_t = segs[i].start
        j = i
        while j + 1 < len(segs) and (segs[j].end - start_t) < target_dur:
            if (segs[j + 1].end - start_t) > float(max_duration_seconds):
                break
            j += 1
        end_t = segs[j].end
        dur = end_t - start_t
        if dur < float(min_duration_seconds) * 0.85 or dur > float(max_duration_seconds) + 2.0:
            continue

        joined = " ".join(s.text.strip() for s in segs[i : j + 1])
        words_lc = [w.lower().strip(".,!?\"'()[]") for w in joined.split()]
        exc_hits = [
            p.score for p in excitement_peaks if p.end_time > start_t and p.start_time < end_t
        ]
        exc_score = max(exc_hits) if exc_hits else 0.0
        hm_hits = [p.value for p in heatmap_pts if p.end_time > start_t and p.start_time < end_t]
        hm_score = max(hm_hits) if hm_hits else 0.0

        hook_hits = sum(1 for w in words_lc[:20] if w in _LOCAL_HOOK_WORDS)
        punct_bonus = min(1.5, joined.count("!") * 0.4 + joined.count("?") * 0.35)
        focus_hits = sum(1 for w in words_lc if w in focus_tokens) if focus_tokens else 0
        density = min(1.0, len(words_lc) / max(10.0, dur * 2.5))

        exc_w = 4.2 if moment_mix == "action" else (2.0 if moment_mix == "dialogue" else 3.2)
        text_w = 1.6 if moment_mix == "dialogue" else 1.0
        total = (
            exc_score * exc_w
            + hm_score * 3.0
            + min(2.2, hook_hits * 0.45 + punct_bonus) * text_w
            + min(3.0, focus_hits * 1.1)
            + density
        )
        scored_windows.append((total, i, j, start_t, end_t, exc_score))

    if not scored_windows:
        return []

    scored_windows.sort(key=lambda item: item[0], reverse=True)
    chosen: list[ClipCandidate] = []
    chosen_ranges: list[tuple[float, float]] = []

    for total_score, i, _j, start_t, end_t, exc_score in scored_windows:
        if any(_window_iou(start_t, end_t, cs, ce) >= 0.25 for cs, ce in chosen_ranges):
            continue
        opening = segs[i].text.strip()
        short_words = opening.split()[:7]
        raw_title = " ".join(short_words).strip(" ,;:-") or f"Momen #{len(chosen) + 1}"
        if creator and creator.lower() not in raw_title.lower():
            prefixed = f"{creator}: {raw_title}"
            if len(prefixed) <= 58:
                raw_title = prefixed
        safe_title = sanitize_platform_safe_text(raw_title)[:54].strip()
        safe_hook = sanitize_platform_safe_text(opening[:96].strip())
        hook_s = max(5, min(10, int(round(5 + min(5.0, total_score * 0.7)))))
        ret_s = max(5, min(9, int(round(5 + min(4.0, total_score * 0.55)))))
        reasons: list[str] = ["Auto-Highlight Lokal (0 token)"]
        if exc_score >= 0.4:
            reasons.append(f"puncak energi audio ({exc_score:.2f})")
        if focus_tokens:
            reasons.append("cocok fokus kata kunci")
        chosen.append(
            ClipCandidate(
                title=safe_title or f"Highlight #{len(chosen) + 1}",
                hook_line=safe_hook,
                start_seconds=round(start_t, 3),
                end_seconds=round(end_t, 3),
                reason=", ".join(reasons).capitalize() + ".",
                hook_score=hook_s,
                retention_score=ret_s,
                completeness_score=7,
            )
        )
        chosen_ranges.append((start_t, end_t))
        if len(chosen) >= max_clips:
            break

    _notify(
        progress_callback,
        f"Auto-Highlight Lokal menemukan {len(chosen)} klip terbaik (0 token API).",
    )
    return chosen


__all__ = [
    "EXTRA_FALLBACK_MODELS",
    "LLMClipItem",
    "LLMClipSelectionResponse",
    "SYSTEM_INSTRUCTION",
    "_create_interaction_with_fallback",
    "_is_transient_api_error",
    "_strip_json_fences",
    "build_analysis_prompt",
    "global_rank_clips",
    "polish_clip_boundaries",
    "refine_clips",
    "select_clips",
    "select_clips_local_heuristic",
]
