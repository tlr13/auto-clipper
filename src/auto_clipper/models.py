"""Typed domain models shared across the Auto Clipper pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["youtube", "local", "gdrive"]
DiscoveryPlatform = Literal["youtube", "twitch", "both"]
MomentMix = Literal["balanced", "action", "dialogue"]
LLMProvider = Literal["gemini", "openrouter", "openai_compatible", "ollama"]
HardwareEncoderChoice = Literal["auto", "nvenc", "qsv", "amf", "cpu"]
LayoutMode = Literal[
    "original",
    "auto_ai",
    "vertical_crop",
    "vertical_blur",
    "vertical_split",
    "vertical_dual_split",
    "portrait_crop",
    "portrait_blur",
    "square_crop",
    "square_blur",
]
FacecamPosition = Literal[
    "auto",
    "top_left",
    "top_right",
    "mid_left",
    "mid_right",
    "bottom_left",
    "bottom_right",
]
CaptionStyle = Literal[
    "none",
    "hormozi",
    "youtube_yellow",
    "mrbeast",
    "box_red",
    "box_yellow",
    "neon",
    "clean",
    "minimal_white",
    "editorial_warm",
    "arcade_retro",
]
SubtitleSource = Literal["gemini_audio", "groq_whisper", "whisper", "captions"]
SubtitleTranslationMode = Literal["none", "bilingual_en", "translate_en"]
SubtitleTargetLanguage = Literal["en", "id", "ja", "ko", "zh", "es", "fr", "ar"]
CaptionLanguage = Literal["auto", "en", "id"]
TextCaseMode = Literal["theme", "uppercase", "original", "title"]
HookDurationMode = Literal["timed", "entire"]
OutroSfxMode = Literal["overlay", "append_freeze"]
HookTextSource = Literal["title", "hook_line"]
HookBannerStyle = Literal["dark_box", "white_pill", "yellow_pill", "black_pill", "red_gradient"]
EditorialIntroMode = Literal["cold_open", "overlay_duck"]
VoiceoverSource = Literal["none", "ai_tts", "custom_file"]
TTSVoiceName = Literal["Puck", "Kore", "Charon", "Fenrir", "Aoede", "Zephyr"]
ColorGradePreset = Literal["none", "auto", "subtle", "neutral_punch", "warm_cinematic"]
WatermarkType = Literal["text", "image"]
WatermarkPosition = Literal["top_left", "top_right", "bottom_left", "bottom_right", "center"]
RenderMode = Literal["separate", "merged", "narrated_story"]
StoryStyle = Literal["breakdown", "top_moments", "recap"]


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


class ExcitementPeak(BaseModel):
    """An audio excitement spike (loudness jump + 2-4 kHz raised voice energy)."""

    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., ge=0.0)
    score: float = Field(..., ge=0.0, le=1.0)
    loudness_jump_db: float = 0.0
    voice_energy_ratio: float = 0.0


class VideoSource(BaseModel):
    """Represents an ingested source media and optional multi-signal metadata."""

    source_type: SourceType
    original_input: str
    local_path: Path
    title: str
    channel_name: str | None = None
    video_id: str | None = None
    duration_seconds: float | None = None
    is_audio_only: bool = False
    transcript_source: str | None = None
    chapters: list[Chapter] = Field(default_factory=list)
    heatmap: list[HeatmapPoint] = Field(default_factory=list)
    excitement_peaks: list[ExcitementPeak] = Field(default_factory=list)


class WordTimestamp(BaseModel):
    """Word-level timing emitted by YouTube json3 captions or faster-whisper."""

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
    translation_en: str | None = None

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


class SocialCaptionPack(BaseModel):
    """Ready-to-upload social metadata tailored for YouTube Shorts, TikTok, and IG/FB Reels."""

    youtube_title: str = Field(..., description="Punchy YouTube Shorts title (<= 90 chars).")
    youtube_description: str = Field(
        ...,
        description="YouTube Shorts description with hook, creator credit, and #shorts hashtags.",
    )
    tiktok_caption: str = Field(
        ...,
        description="Scroll-stopping TikTok caption with engaging question CTA and hashtags.",
    )
    reels_caption: str = Field(
        ...,
        description="Instagram & Facebook Reels caption with clean hook, credit, and hashtags.",
    )
    hashtags: list[str] = Field(
        default_factory=list,
        description="Clean list of relevant hashtags starting with '#'.",
    )

    def to_copy_text(self, *, clip_title: str = "") -> str:
        """Render a clean plain-text export ready to save next to the rendered MP4."""
        tags_line = " ".join(self.hashtags)
        sections = [
            f"=== {clip_title} ===" if clip_title else "=== SOCIAL CAPTION PACK ===",
            "",
            "[YOUTUBE SHORTS - TITLE]",
            self.youtube_title,
            "",
            "[YOUTUBE SHORTS - DESCRIPTION]",
            self.youtube_description,
            "",
            "[TIKTOK CAPTION]",
            self.tiktok_caption,
            "",
            "[INSTAGRAM & FACEBOOK REELS CAPTION]",
            self.reels_caption,
        ]
        if tags_line:
            sections.extend(["", "[HASHTAGS]", tags_line])
        return "\n".join(sections).strip() + "\n"


class EditorialCommentary(BaseModel):
    """Original host commentary script & metadata for transformative Reels/Shorts editing."""

    intro_script: str = Field(
        default="",
        description="Punchy 1-2 sentence narrator commentary hook (8-18 words, ~2.5-4.5s spoken).",
    )
    outro_script: str = Field(
        default="",
        description="Optional short closing question/takeaway to spark comments (6-12 words).",
    )
    context_badge: str = Field(
        default="",
        description="Short 2-3 word editorial badge (e.g. STREAM BREAKDOWN, ANALISIS KLIP).",
    )
    delivery_style: str = Field(
        default="energetic, curious short-form host with crisp pacing",
        description="Vocal direction passed to Gemini 3.8 TTS speech_metadata.style.",
    )
    language: CaptionLanguage = "auto"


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
    excitement_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional audio loudness/raised-voice excitement overlap score (0.0-1.0).",
    )
    selected: bool = Field(
        default=True,
        description="Whether this candidate is approved for FFmpeg rendering.",
    )
    is_manual: bool = Field(
        default=False,
        description="True when this clip range was added manually by the user.",
    )
    needs_auto_title: bool = Field(
        default=False,
        description="True when title & hook should be auto-generated from the clip slice.",
    )
    social_caption: SocialCaptionPack | None = Field(
        default=None,
        description="Optional ready-to-upload captions for YouTube Shorts, TikTok, and Reels.",
    )
    editorial_commentary: EditorialCommentary | None = Field(
        default=None,
        description="Optional original narrator commentary for Transformative Editorial Mode.",
    )
    subtitle_override: list[TranscriptSegment] | None = Field(
        default=None,
        description=(
            "Optional user-edited or rendered per-clip transcript segments for zero-token re-burn."
        ),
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
        """Weighted editorial score plus optional audience replay & excitement bonuses."""
        base = (
            0.45 * self.hook_score
            + 0.30 * self.retention_score
            + 0.25 * self.completeness_score
        )
        heatmap_bonus = self.heatmap_score if self.heatmap_score is not None else 0.0
        excitement_bonus = (
            0.6 * self.excitement_score if self.excitement_score is not None else 0.0
        )
        return round(min(10.0, base + heatmap_bonus + excitement_bonus), 2)


class ManualClipSpec(BaseModel):
    """User-supplied timestamp range with optional title/hook for manual VOD clipping."""

    start_seconds: float = Field(..., ge=0.0, description="Manual clip start time in seconds.")
    end_seconds: float = Field(..., gt=0.0, description="Manual clip end time in seconds.")
    title: str = Field(
        default="",
        description="Optional clip title; empty means auto-generate from clip audio/transcript.",
    )
    hook_line: str = Field(default="", description="Optional opening hook text.")
    reason: str = Field(default="", description="Optional note explaining why this moment matters.")

    @model_validator(mode="after")
    def validate_bounds(self) -> ManualClipSpec:
        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Manual clip end_seconds must be strictly greater than start_seconds."
            )
        return self


class ClipSelectionResponse(BaseModel):
    """Structured response schema returned by LLM clip analysis."""

    clips: list[ClipCandidate] = Field(default_factory=list)


class StoryBeat(BaseModel):
    """A single narrated clip beat inside a multi-clip `StoryScript`."""

    candidate_index: int = Field(..., ge=0, description="0-based index into manifest.candidates.")
    chapter_label: str = Field(
        ...,
        description="Short pill label, e.g. '#1 · Uji Nyali Bintang Enam' or 'Part 1: The Setup'.",
    )
    narration_script: str = Field(
        ...,
        description="Host voiceover bridge introducing this beat (8-16 words, spoken cleanly).",
    )
    evidence_seconds: float = Field(default=9.0, ge=3.0, le=30.0)


class StoryScript(BaseModel):
    """Manifest-first script turning 2-5 short clips into one cohesive narrated story video."""

    style: StoryStyle = "breakdown"
    language: CaptionLanguage = "auto"
    story_title: str = Field(
        ...,
        description="Punchy story headline for Opening Pill Banner (<= 65 chars).",
    )
    context_badge: str = Field(
        default="STORY BREAKDOWN",
        description="2-3 uppercase words for top-left editorial badge.",
    )
    opening_hook: str = Field(
        ...,
        description="Spoken host intro framing the whole multi-clip story (10-18 words).",
    )
    beats: list[StoryBeat] = Field(default_factory=list)
    closing_outro: str = Field(
        ...,
        description="Spoken host closing wrap-up / debate question (8-15 words).",
    )
    outro_cta: str = Field(
        default="",
        description="Short closing pill banner CTA (<= 55 chars).",
    )
    delivery_style: str = Field(
        default="energetic, storytelling short-form narrator with crisp pacing"
    )
    social_caption: SocialCaptionPack | None = None


class ClipManifest(BaseModel):
    """Reviewable Stage 1 artifact decoupled from heavy FFmpeg rendering."""

    source: VideoSource
    transcript_path: Path
    moment_mix: MomentMix = "balanced"
    candidates: list[ClipCandidate] = Field(default_factory=list)
    story_script: StoryScript | None = None


class RenderOptions(BaseModel):
    """Visual framing, face-tracking, typography, branding, audio mix, and batch options."""

    layout: LayoutMode = "original"
    facecam_position: FacecamPosition = "top_right"
    enable_face_tracking: bool = False
    crop_x_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    caption_style: CaptionStyle = "none"
    subtitle_source: SubtitleSource = "whisper"
    subtitle_translation: SubtitleTranslationMode = "none"
    subtitle_target_language: SubtitleTargetLanguage = "en"
    caption_font: str = ""
    caption_font_size: int | None = Field(default=None, ge=20, le=160)
    text_case: TextCaseMode = "theme"
    subtitle_y_percent: float | None = Field(default=None, ge=5.0, le=95.0)
    subtitle_offset_seconds: float = Field(default=0.0, ge=-3.0, le=3.0)
    enable_word_alignment: bool = True
    show_opening_hook: bool = False
    hook_banner_style: HookBannerStyle = "dark_box"
    hook_text_source: HookTextSource = "title"
    hook_duration_mode: HookDurationMode = "timed"
    opening_hook_seconds: float = Field(default=4.5, ge=1.0, le=15.0)
    title_font: str = ""
    title_font_size: int | None = Field(default=None, ge=20, le=140)
    title_y_percent: float | None = Field(default=None, ge=3.0, le=90.0)
    title_prefix: str = ""
    title_suffix: str = ""
    words_per_caption: int = Field(default=3, ge=1, le=6)
    # Branding / Watermark
    watermark_enabled: bool = False
    watermark_type: WatermarkType = "text"
    watermark_text: str = ""
    watermark_image_path: Path | None = None
    watermark_position: WatermarkPosition = "top_right"
    watermark_opacity: float = Field(default=0.75, ge=0.05, le=1.0)
    watermark_scale_percent: float = Field(default=16.0, ge=5.0, le=50.0)
    # Creator Attribution (YouTube Source Badge)
    show_source_badge: bool = False
    source_badge_text: str = ""
    # Audio mixing (voice volume, BGM, opening hook SFX)
    original_audio_volume: float = Field(default=1.0, ge=0.0, le=2.5)
    bgm_enabled: bool = False
    bgm_path: Path | None = None
    bgm_volume: float = Field(default=0.20, ge=0.0, le=1.0)
    bgm_start_offset: float = Field(default=0.0, ge=0.0)
    hook_sfx_enabled: bool = False
    hook_sfx_path: Path | None = None
    hook_sfx_volume: float = Field(default=0.80, ge=0.0, le=1.0)
    outro_sfx_enabled: bool = False
    outro_sfx_path: Path | None = None
    outro_sfx_volume: float = Field(default=0.90, ge=0.0, le=1.5)
    outro_sfx_mode: OutroSfxMode = "overlay"
    # Transformative Editorial Mode (Instagram Reels Originality & Meaningful Enhancement)
    transformative_mode: bool = False
    editorial_intro_mode: EditorialIntroMode = "cold_open"
    voiceover_source: VoiceoverSource = "none"
    voiceover_language: CaptionLanguage = "auto"
    voiceover_voice: TTSVoiceName = "Puck"
    voiceover_custom_path: Path | None = None
    voiceover_volume: float = Field(default=1.15, ge=0.2, le=2.5)
    voiceover_duck_volume: float = Field(default=0.16, ge=0.0, le=0.6)
    enable_dynamic_zoom: bool = False
    dynamic_zoom_scale: float = Field(default=1.08, ge=1.02, le=1.20)
    dynamic_zoom_interval: float = Field(default=4.0, ge=2.0, le=10.0)
    show_progress_bar: bool = False
    progress_bar_color: str = "0xF22914"
    show_editorial_badge: bool = False
    editorial_badge_text: str = ""
    # Color grading, HDR->SDR tonemapping, dead-air jump-cuts, & broadcast audio mastering
    color_grade: ColorGradePreset = "none"
    auto_hdr_tonemap: bool = True
    enable_dead_air_cut: bool = False
    dead_air_threshold_seconds: float = Field(default=0.70, ge=0.35, le=2.5)
    remove_filler_words: bool = True
    enable_audio_edge_fades: bool = True
    two_pass_loudnorm: bool = False
    # Cutting precision, naming, encoder & batch mode
    enable_audio_pause_snap: bool = False
    file_name_prefix: str = ""
    file_name_suffix: str = ""
    hardware_encoder: HardwareEncoderChoice = "auto"
    render_mode: RenderMode = "separate"
    compilation_title: str = ""
    story_style: StoryStyle = "breakdown"
    story_clip_max_seconds: float = Field(default=9.0, ge=4.0, le=25.0)
    story_enable_tts: bool = True
    story_keep_separate_clips: bool = False
    isolate_render_subfolders: bool = False
    allow_full_video_fallback: bool = False


class RenderedClip(BaseModel):
    """A cut video clip saved on disk."""

    candidate: ClipCandidate
    output_path: Path
    duration_seconds: float
    candidate_index: int | None = None
    loudness_lufs: float | None = None
    true_peak_dbtp: float | None = None
    dead_air_removed_seconds: float = 0.0


class FailedClipRender(BaseModel):
    """Records a clip that failed during a batch render so it can be retried selectively."""

    candidate_index: int
    title: str
    error: str


class PipelineResult(BaseModel):
    """End-to-end result for a single Auto Clipper job."""

    source: VideoSource
    transcript_path: Path
    manifest_path: Path | None = None
    manifest: ClipManifest | None = None
    clips: list[RenderedClip] = Field(default_factory=list)
    failed_clips: list[FailedClipRender] = Field(default_factory=list)
    compilation_path: Path | None = None
    story_path: Path | None = None
    story_duration_seconds: float | None = None
    zip_path: Path | None = None


class DiscoveredVideo(BaseModel):
    """A viral candidate video returned by Auto Video Discovery (YouTube or Twitch)."""

    video_id: str
    title: str
    url: str
    channel: str
    platform: Literal["youtube", "twitch", "other"] = "youtube"
    thumbnail_url: str | None = None
    duration_seconds: float | None = None
    view_count: int | None = None
    upload_date: str | None = None
    age_hours: float | None = None
    views_per_hour: float = 0.0
    viral_score: float = 0.0
    has_heatmap: bool | None = None
