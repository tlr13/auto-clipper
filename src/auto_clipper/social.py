"""Ready-to-upload social caption & hashtag generator for YouTube Shorts, TikTok, and Reels."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.analyze import _create_interaction_with_fallback, _strip_json_fences
from auto_clipper.config import Settings
from auto_clipper.models import (
    CaptionLanguage,
    ClipCandidate,
    ClipManifest,
    SocialCaptionPack,
    Transcript,
)

ProgressCallback = Callable[[str], None]

SOCIAL_SYSTEM_INSTRUCTION = (
    "You are a viral short-form social media strategist writing high-CTR titles, "
    "scroll-stopping captions, and targeted hashtags for YouTube Shorts, TikTok, "
    "Instagram Reels, and Facebook Reels. Always keep titles punchy, never clickbait-spammy, "
    "include clean creator credit when provided, and return strictly valid JSON matching the "
    "requested schema."
)


class _LLMCaptionItem(BaseModel):
    clip_index: int = Field(..., ge=1, description="1-based index of the clip from the prompt.")
    youtube_title: str = Field(
        ...,
        description="Punchy, curiosity-driven YouTube Shorts title under 85 characters.",
    )
    youtube_description: str = Field(
        ...,
        description="Short YouTube Shorts description (2-3 lines + credit + #shorts + 4-6 tags).",
    )
    tiktok_caption: str = Field(
        ...,
        description="Punchy 1-2 line TikTok caption with an engaging question + 4-6 tags.",
    )
    reels_caption: str = Field(
        ...,
        description="Clean Instagram & Facebook Reels caption (hook line + credit + 5-8 tags).",
    )
    hashtags: list[str] = Field(
        default_factory=list,
        description="5 to 8 relevant hashtags, each starting with '#'.",
    )


class _LLMCaptionBatchResponse(BaseModel):
    captions: list[_LLMCaptionItem] = Field(default_factory=list)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def _normalize_hashtags(raw_tags: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for tag in raw_tags:
        token = tag.strip().replace(" ", "")
        if not token:
            continue
        if not token.startswith("#"):
            token = f"#{token}"
        key = token.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(token)
    return cleaned


def _extract_transcript_excerpt(
    transcript: Transcript | None,
    start_seconds: float,
    end_seconds: float,
    *,
    max_chars: int = 380,
) -> str:
    if transcript is None or not transcript.segments:
        return ""
    lines = [
        seg.text.strip()
        for seg in transcript.segments
        if seg.end > start_seconds and seg.start < end_seconds and seg.text.strip()
    ]
    joined = " ".join(lines)
    if len(joined) > max_chars:
        return joined[: max_chars - 3].rstrip() + "..."
    return joined


def build_social_caption_prompt(
    clips: list[ClipCandidate],
    *,
    source_title: str,
    transcript: Transcript | None = None,
    language: CaptionLanguage = "auto",
    creator_credit: str = "",
) -> str:
    """Build a single batched prompt to generate ready-to-upload captions for all clips."""
    lang_rules: dict[CaptionLanguage, str] = {
        "auto": "Write all titles and captions in the SAME language as the video/clips.",
        "en": "Write all titles and captions in natural, punchy English (for global/US audience).",
        "id": "Write all titles and captions in natural, engaging Bahasa Indonesia.",
    }

    credit_line = (
        f"Creator credit to include cleanly in descriptions/captions: {creator_credit.strip()}"
        if creator_credit.strip()
        else "Include a polite short credit referencing the original creator/source title if clear."
    )

    header = [
        f"Generate ready-to-upload social media captions for {len(clips)} short-form clips "
        f"extracted from: \"{source_title}\".",
        lang_rules.get(language, lang_rules["auto"]),
        credit_line,
        (
            "Guidelines:\n"
            "- Return one entry per clip matching its exact `clip_index` (1..N).\n"
            "- `youtube_title`: max 85 chars, high curiosity/emotion, no hashtag spam.\n"
            "- `youtube_description`: 1-2 short lines + creator credit + `#shorts` + 4-6 tags.\n"
            "- `tiktok_caption`: punchy hook + short question to spark comments + 4-6 tags.\n"
            "- `reels_caption`: clean IG/FB Reels caption + credit + 5-8 targeted tags.\n"
            "- Avoid generic spam tags like #fypシ or #viral123; mix broad + niche tags."
        ),
    ]

    clip_blocks: list[str] = []
    for idx, clip in enumerate(clips, start=1):
        excerpt = _extract_transcript_excerpt(transcript, clip.start_seconds, clip.end_seconds)
        block = [
            f"Clip #{idx}:",
            f"- Title: {clip.title}",
            f"- Hook: {clip.hook_line or clip.title}",
            f"- Why engaging: {clip.reason}",
            f"- Duration: {clip.duration_seconds:.1f}s",
        ]
        if excerpt:
            block.append(f"- Spoken excerpt: {excerpt}")
        clip_blocks.append("\n".join(block))

    return "\n\n".join(header) + "\n\n" + "\n\n".join(clip_blocks)


def generate_social_captions(
    manifest: ClipManifest,
    settings: Settings,
    *,
    only_selected: bool = True,
    skip_existing: bool = False,
    language: CaptionLanguage = "auto",
    creator_credit: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    on_batch_complete: Callable[[ClipManifest], None] | None = None,
    retry_delay_seconds: float = 2.0,
) -> ClipManifest:
    """Generate ready-to-upload social captions for clips in `manifest` in batched Gemini calls."""
    target_indices = [
        idx
        for idx, clip in enumerate(manifest.candidates)
        if ((not only_selected) or clip.selected)
        and ((not skip_existing) or clip.social_caption is None)
    ]
    if not target_indices:
        return manifest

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
        genai_client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options={
                "timeout": 45_000,
                "retry_options": {"attempts": 1},
            },
        )

    transcript: Transcript | None = None
    if manifest.transcript_path.is_file():
        try:
            transcript = Transcript.model_validate_json(
                manifest.transcript_path.read_text(encoding="utf-8")
            )
        except Exception:
            transcript = None

    # Process in batches of up to 8 clips so JSON stays concise and never hits output limits
    batch_size = 8
    updated_candidates = list(manifest.candidates)
    schema = _LLMCaptionBatchResponse.model_json_schema()
    active_model = settings.gemini_model

    for start_pos in range(0, len(target_indices), batch_size):
        batch_indices = target_indices[start_pos : start_pos + batch_size]
        batch_clips = [updated_candidates[i] for i in batch_indices]

        _notify(
            progress_callback,
            f"Membuat caption siap upload untuk klip {start_pos + 1}-"
            f"{start_pos + len(batch_clips)} dari {len(target_indices)} "
            f"dengan {active_model}...",
        )
        prompt = build_social_caption_prompt(
            batch_clips,
            source_title=manifest.source.title,
            transcript=transcript,
            language=language,
            creator_credit=creator_credit,
        )

        interaction, active_model = _create_interaction_with_fallback(
            genai_client,
            primary_model=active_model,
            fallback_model=settings.gemini_fallback_model,
            prompt=prompt,
            schema=schema,
            system_instruction=SOCIAL_SYSTEM_INSTRUCTION,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        raw_output = getattr(interaction, "output_text", None) or ""
        if not raw_output.strip():
            continue

        parsed = _LLMCaptionBatchResponse.model_validate_json(_strip_json_fences(raw_output))
        for item in parsed.captions:
            local_pos = item.clip_index - 1
            if 0 <= local_pos < len(batch_indices):
                orig_idx = batch_indices[local_pos]
                pack = SocialCaptionPack(
                    youtube_title=item.youtube_title.strip(),
                    youtube_description=item.youtube_description.strip(),
                    tiktok_caption=item.tiktok_caption.strip(),
                    reels_caption=item.reels_caption.strip(),
                    hashtags=_normalize_hashtags(item.hashtags),
                )
                updated_candidates[orig_idx] = updated_candidates[orig_idx].model_copy(
                    update={"social_caption": pack}
                )

        if on_batch_complete is not None:
            on_batch_complete(manifest.model_copy(update={"candidates": list(updated_candidates)}))

    _notify(progress_callback, "Caption siap upload selesai dibuat untuk seluruh klip terpilih.")
    return manifest.model_copy(update={"candidates": updated_candidates})


def save_caption_sidecar(clip_mp4_path: Path, candidate: ClipCandidate) -> Path | None:
    """Write a companion `.caption.txt` next to `clip_mp4_path` if `social_caption` exists."""
    if candidate.social_caption is None:
        return None
    sidecar = clip_mp4_path.with_suffix(".caption.txt")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        candidate.social_caption.to_copy_text(clip_title=candidate.title),
        encoding="utf-8",
    )
    return sidecar


def sync_existing_caption_sidecars(manifest: ClipManifest, output_dir: Path) -> list[Path]:
    """Write `.caption.txt` sidecars next to already-rendered `.mp4` files for this manifest."""
    if not output_dir.is_dir():
        return []
    stem = manifest.source.video_id or manifest.source.local_path.stem
    selected_clips = [c for c in manifest.candidates if c.selected]
    written: list[Path] = []
    for idx, clip in enumerate(selected_clips, start=1):
        if clip.social_caption is None:
            continue
        pattern = f"{stem}_clip{idx:02d}_*.mp4"
        for mp4_file in sorted(output_dir.glob(pattern)):
            sidecar = save_caption_sidecar(mp4_file, clip)
            if sidecar is not None:
                written.append(sidecar)
    return written


def export_manifest_captions(manifest: ClipManifest, output_dir: Path) -> Path:
    """Export all generated captions from a manifest into one combined `.captions.txt` file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = manifest.source.video_id or manifest.source.local_path.stem
    export_path = output_dir / f"{stem}_all_captions.txt"

    blocks: list[str] = []
    for idx, clip in enumerate(manifest.candidates, start=1):
        if clip.social_caption is not None:
            blocks.append(
                clip.social_caption.to_copy_text(clip_title=f"CLIP #{idx}: {clip.title}")
            )

    export_path.write_text("\n\n".join(blocks), encoding="utf-8")
    return export_path
