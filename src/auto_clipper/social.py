"""Ready-to-upload social caption & hashtag generator for YouTube Shorts, TikTok, and Reels."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.llm import build_gemini_client, generate_structured_json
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
    "strictly platform-safe and advertiser/FYP-friendly (never use words that trigger "
    "automated moderation or safety filters), include clean creator credit when provided, "
    "and return strictly valid JSON matching the requested schema."
)

PLATFORM_SAFE_PROMPT_RULES = (
    "STRICT PLATFORM SAFETY & MODERATION RULES (TikTok, YouTube Shorts, IG/FB Reels):\n"
    "- NEVER use words or hashtags that trigger automated moderation, shadow-filtering, "
    "safety review, or 'Not eligible for the For You feed' penalties—in BOTH English and "
    "Bahasa Indonesia.\n"
    "- Forbidden categories to avoid verbatim (even if spoken in the transcript or source title):\n"
    "  1. Weapons, military vehicles/hardware, explosives & violence: e.g. 'tank', 'gun', "
    "'rifle', 'pistol', 'weapon', 'bomb', 'explosion', 'grenade', 'shoot', 'kill', 'killed', "
    "'murder', 'blood', 'gore', 'war', 'terror', 'attack', 'senjata', 'senapan', 'bom', "
    "'ledakan', 'meledak', 'tembak', 'bunuh', 'dibunuh', 'darah', 'perang', 'teror', 'bacok'.\n"
    "  2. Self-harm, dangerous acts, drugs, alcohol & gambling: e.g. 'suicide', 'overdose', "
    "'drugs', 'cocaine', 'meth', 'weed', 'gambling', 'casino', 'scam', 'bunuh diri', "
    "'narkoba', 'sabu', 'ganja', 'judi', 'judol', 'penipuan'.\n"
    "  3. Harassment, demeaning labels, profanity, slurs & explicit terms: e.g. 'unhinged', "
    "'psycho', 'lunatic', 'idiot', 'moron', 'freak', swear words, 'naked', 'nude', 'nsfw', "
    "'sinting', 'tolol', 'bego', 'goblok', 'telanjang', 'bokep', 'porno'.\n"
    "- ALWAYS paraphrase into vivid, natural, algorithm-safe wording instead! Examples:\n"
    "  * 'thought a tank rolled in' -> 'thought a massive truck rolled in' / 'heard a wild boom'\n"
    "  * 'most unhinged guide/woman' -> 'most chaotic guide' / 'most unpredictable encounter'\n"
    "  * 'killed half the lobby' -> 'eliminated half the lobby' / 'dominated the whole match'\n"
    "  * 'ledakan bom' -> 'suara dentuman kencang' / 'kejutan bikin kaget'\n"
    "- NEVER put any blocked or sensitive term inside `#hashtags`."
)

# High-confidence deterministic replacements (safety net if LLM echoes risky words from transcript)
MODERATION_WORD_REPLACEMENTS: dict[str, str] = {
    # Multi-word phrases first
    "bunuh diri": "krisis",
    "self-harm": "crisis",
    "self harm": "crisis",
    # English: weapons, military, explosives & violence
    "tank": "giant vehicle",
    "tanks": "giant vehicles",
    "bomb": "blast",
    "bombs": "blasts",
    "bombed": "crashed",
    "explosion": "outburst",
    "explosions": "outbursts",
    "explode": "erupt",
    "exploded": "erupted",
    "grenade": "spark",
    "grenades": "sparks",
    "weapon": "gear",
    "weapons": "gear",
    "gun": "blaster",
    "guns": "blasters",
    "rifle": "blaster",
    "rifles": "blasters",
    "pistol": "blaster",
    "pistols": "blasters",
    "kill": "beat",
    "kills": "eliminations",
    "killed": "eliminated",
    "killing": "dominating",
    "murder": "defeat",
    "murdered": "defeated",
    "blood": "red",
    "bloody": "intense",
    "gore": "intense",
    "terrorist": "villain",
    "terrorism": "chaos",
    # English: self-harm, drugs, scams
    "suicide": "crisis",
    "suicidal": "overwhelmed",
    "overdose": "overload",
    "cocaine": "substance",
    "heroin": "substance",
    "meth": "substance",
    "fentanyl": "substance",
    "scam": "trick",
    "scammer": "trickster",
    "scammers": "tricksters",
    # English: harassment, derogatory labels, profanity, explicit
    "unhinged": "wild",
    "psychopath": "chaotic",
    "psycho": "chaotic",
    "lunatic": "chaotic",
    "idiot": "clueless",
    "idiots": "clueless",
    "moron": "clueless",
    "retard": "clueless",
    "retarded": "clueless",
    "bullshit": "nonsense",
    "fucking": "freaking",
    "fucked": "messed up",
    "fucker": "troublemaker",
    "fuck": "freaking",
    "shit": "stuff",
    "bitches": "rivals",
    "bitch": "rival",
    "asshole": "jerk",
    "bastard": "jerk",
    "naked": "censored",
    "nude": "censored",
    "nudes": "censored",
    "porn": "censored",
    "nsfw": "censored",
    # Indonesian: weapons, violence, drugs, gambling, slurs, explicit
    "pembunuhan": "insiden",
    "membunuh": "mengalahkan",
    "dibunuh": "dikalahkan",
    "bunuh": "kalahkan",
    "ledakan": "dentuman",
    "meledak": "heboh",
    "bom": "kejutan",
    "senjata": "peralatan",
    "senapan": "peralatan",
    "granat": "peralatan",
    "menembak": "membidik",
    "ditembak": "terkena",
    "tembak": "bidik",
    "dibacok": "diserbu",
    "bacok": "serbu",
    "narkoba": "barang terlarang",
    "sabu": "barang terlarang",
    "ganja": "barang terlarang",
    "judol": "permainan",
    "judi": "permainan",
    "sinting": "nekat",
    "tolol": "polos",
    "goblok": "polos",
    "bego": "polos",
    "bangsat": "nekat",
    "bajingan": "nekat",
    "kontol": "sensor",
    "memek": "sensor",
    "ngentot": "sensor",
    "bokep": "sensor",
    "porno": "sensor",
    "telanjang": "sensor",
}

# Exact / token-level blocked hashtag words (including short roots that shouldn't substring-match)
_BLOCKED_HASHTAG_TOKENS: frozenset[str] = frozenset(
    {
        *MODERATION_WORD_REPLACEMENTS.keys(),
        "war",
        "drug",
        "drugs",
        "weed",
        "violence",
        "violent",
        "terror",
        "gambling",
        "casino",
        "perang",
        "teror",
        "darah",
        "penipuan",
        "slot",
    }
)

# Unambiguous longer stems rejected inside compound hashtags (e.g. #unhingedwoman)
_BLOCKED_HASHTAG_SUBSTRINGS: tuple[str, ...] = (
    "unhinged",
    "suicide",
    "suicidal",
    "murder",
    "explosion",
    "grenade",
    "weapon",
    "terrorist",
    "terrorism",
    "cocaine",
    "heroin",
    "fentanyl",
    "overdose",
    "psychopath",
    "psycho",
    "lunatic",
    "killed",
    "killing",
    "bloody",
    "bullshit",
    "fucking",
    "fucked",
    "fuck",
    "bitch",
    "asshole",
    "bastard",
    "retard",
    "nsfw",
    "porn",
    "narkoba",
    "pembunuhan",
    "bunuhdiri",
    "judol",
    "sinting",
    "goblok",
    "bangsat",
    "bajingan",
    "kontol",
    "memek",
    "ngentot",
    "bokep",
    "porno",
    "telanjang",
)

_SORTED_TRIGGER_TERMS = sorted(MODERATION_WORD_REPLACEMENTS.keys(), key=len, reverse=True)
_TRIGGER_PATTERN = re.compile(
    r"(?<!#)(?:\b(?P<art>an|a)\s+)?\b(?P<term>"
    + "|".join(re.escape(term) for term in _SORTED_TRIGGER_TERMS)
    + r")\b",
    flags=re.IGNORECASE,
)
_INLINE_HASHTAG_PATTERN = re.compile(r"(?:(?<=^)|(?<=\s))#([A-Za-z0-9_]+)")
_HASHTAG_TOKEN_SPLIT_PATTERN = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+")


def _is_blocked_hashtag(tag: str) -> bool:
    """Return True if a hashtag body contains moderation-triggering vocabulary."""
    body = tag.lstrip("#").strip()
    if not body:
        return True
    lowered = body.lower()
    if lowered in _BLOCKED_HASHTAG_TOKENS:
        return True
    tokens = [tok.lower() for tok in _HASHTAG_TOKEN_SPLIT_PATTERN.findall(body)]
    if any(tok in _BLOCKED_HASHTAG_TOKENS for tok in tokens):
        return True
    return any(stem in lowered for stem in _BLOCKED_HASHTAG_SUBSTRINGS)


def _match_case(template: str, replacement: str) -> str:
    """Match uppercase / titlecase / lowercase styling of the original word."""
    if not template or not replacement:
        return replacement
    if template.isupper():
        return replacement.upper()
    if template[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement.lower()


def find_moderation_trigger_words(text: str) -> list[str]:
    """Return unique lowercased moderation-trigger words/hashtags detected in `text`."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_HASHTAG_PATTERN.finditer(text):
        raw_tag = f"#{match.group(1)}"
        if _is_blocked_hashtag(raw_tag):
            key = raw_tag.lower()
            if key not in seen:
                seen.add(key)
                found.append(key)
    for match in _TRIGGER_PATTERN.finditer(text):
        key = match.group("term").lower()
        if key not in seen:
            seen.add(key)
            found.append(key)
    return found


def sanitize_platform_safe_text(text: str) -> str:
    """Replace moderation-trigger words and drop risky inline hashtags safely."""
    if not text:
        return text

    # 1. Drop risky inline hashtags first so word replacements never break `#hashtag` syntax
    def _filter_inline_hashtag(match: re.Match[str]) -> str:
        raw_tag = match.group(0)
        return "" if _is_blocked_hashtag(raw_tag) else raw_tag

    cleaned = _INLINE_HASHTAG_PATTERN.sub(_filter_inline_hashtag, text)

    # 2. Replace high-confidence trigger words/phrases with case & English article preservation
    def _replace_trigger(match: re.Match[str]) -> str:
        art = match.group("art")
        term = match.group("term")
        replacement = MODERATION_WORD_REPLACEMENTS.get(term.lower(), term)
        styled = _match_case(term, replacement)
        if not art:
            return styled

        needs_an = replacement[0].lower() in "aeiou"
        if art.isupper() and term.isupper():
            new_art = "AN" if needs_an else "A"
        elif art[0].isupper():
            new_art = "An" if needs_an else "A"
        else:
            new_art = "an" if needs_an else "a"
        return f"{new_art} {styled}"

    cleaned = _TRIGGER_PATTERN.sub(_replace_trigger, cleaned)

    # 3. Clean duplicate horizontal whitespace per line while preserving intentional line breaks
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(lines).strip()


def sanitize_social_caption_pack(pack: SocialCaptionPack) -> SocialCaptionPack:
    """Return a platform-safe copy of `SocialCaptionPack` with sanitized text and hashtags."""
    return pack.model_copy(
        update={
            "youtube_title": sanitize_platform_safe_text(pack.youtube_title),
            "youtube_description": sanitize_platform_safe_text(pack.youtube_description),
            "tiktok_caption": sanitize_platform_safe_text(pack.tiktok_caption),
            "reels_caption": sanitize_platform_safe_text(pack.reels_caption),
            "hashtags": _normalize_hashtags(pack.hashtags, safe_mode=True),
        }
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


def _normalize_hashtags(raw_tags: list[str], *, safe_mode: bool = False) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for tag in raw_tags:
        token = tag.strip().replace(" ", "")
        if not token:
            continue
        if not token.startswith("#"):
            token = f"#{token}"
        if safe_mode and _is_blocked_hashtag(token):
            continue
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
    creator_name: str = "",
    safe_mode: bool = True,
) -> str:
    """Build a single batched prompt to generate ready-to-upload captions for all clips."""
    lang_rules: dict[CaptionLanguage, str] = {
        "auto": "Write all titles and captions in the SAME language as the video/clips.",
        "en": "Write all titles and captions in natural, punchy English (for global/US audience).",
        "id": "Write all titles and captions in natural, engaging Bahasa Indonesia.",
    }

    effective_creator = creator_credit.strip() or creator_name.strip()
    credit_line = (
        f"Streamer / Creator: {effective_creator}. Naturally mention \"{effective_creator}\" in "
        "`youtube_title`, `tiktok_caption`, and `reels_caption` (for searchability & viewer "
        "recognition), include clean creator credit in descriptions, and include a clean creator "
        f"hashtag derived from \"{effective_creator}\" in `hashtags`."
        if effective_creator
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
    if safe_mode:
        header.append(PLATFORM_SAFE_PROMPT_RULES)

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
    safe_mode: bool | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    on_batch_complete: Callable[[ClipManifest], None] | None = None,
    retry_delay_seconds: float = 2.0,
) -> ClipManifest:
    """Generate ready-to-upload social captions for clips in `manifest` in batched Gemini calls."""
    use_safe_mode = settings.safe_social_captions if safe_mode is None else safe_mode
    target_indices = [
        idx
        for idx, clip in enumerate(manifest.candidates)
        if ((not only_selected) or clip.selected)
        and ((not skip_existing) or clip.social_caption is None)
    ]
    if not target_indices:
        return manifest

    genai_client = client
    if genai_client is None and settings.llm_provider == "gemini":
        genai_client = build_gemini_client(settings)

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
    active_model = (
        settings.gemini_model
        if (genai_client is not None or settings.llm_provider == "gemini")
        else (settings.openai_model or "")
    )

    for start_pos in range(0, len(target_indices), batch_size):
        batch_indices = target_indices[start_pos : start_pos + batch_size]
        batch_clips = [updated_candidates[i] for i in batch_indices]

        _notify(
            progress_callback,
            f"Membuat caption siap upload untuk klip {start_pos + 1}-"
            f"{start_pos + len(batch_clips)} dari {len(target_indices)} "
            f"dengan {active_model or settings.llm_provider}...",
        )
        prompt = build_social_caption_prompt(
            batch_clips,
            source_title=manifest.source.title,
            transcript=transcript,
            language=language,
            creator_credit=creator_credit,
            creator_name=manifest.source.channel_name or "",
            safe_mode=use_safe_mode,
        )

        clean_json, active_model = generate_structured_json(
            settings=settings,
            prompt=prompt,
            schema=schema,
            system_instruction=SOCIAL_SYSTEM_INSTRUCTION,
            active_model=active_model or None,
            client=genai_client,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        if not clean_json.strip():
            continue

        parsed = _LLMCaptionBatchResponse.model_validate_json(clean_json)
        for item in parsed.captions:
            local_pos = item.clip_index - 1
            if 0 <= local_pos < len(batch_indices):
                orig_idx = batch_indices[local_pos]
                pack = SocialCaptionPack(
                    youtube_title=item.youtube_title.strip(),
                    youtube_description=item.youtube_description.strip(),
                    tiktok_caption=item.tiktok_caption.strip(),
                    reels_caption=item.reels_caption.strip(),
                    hashtags=_normalize_hashtags(item.hashtags, safe_mode=use_safe_mode),
                )
                if use_safe_mode:
                    pack = sanitize_social_caption_pack(pack)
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
