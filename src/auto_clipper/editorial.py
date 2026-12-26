"""Transformative Editorial Mode: AI commentary scripts, Gemini 3.8 TTS, & originality audit."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from auto_clipper.config import Settings
from auto_clipper.llm import (
    build_gemini_client,
    generate_structured_json,
    is_transient_api_error,
)
from auto_clipper.models import (
    CaptionLanguage,
    ClipCandidate,
    ClipManifest,
    EditorialCommentary,
    ExcitementPeak,
    HeatmapPoint,
    RenderOptions,
    Transcript,
    TTSVoiceName,
)
from auto_clipper.social import (
    PLATFORM_SAFE_PROMPT_RULES,
    sanitize_platform_safe_text,
)

ProgressCallback = Callable[[str], None]

TTS_VOICE_CATALOG: dict[TTSVoiceName, str] = {
    "Puck": "Puck — Enerjik & Santai (Cocok Host Stream/Viral)",
    "Kore": "Kore — Tegas & Jernih (Cocok Breakdown/Storytelling)",
    "Fenrir": "Fenrir — Berat & Dramatis (Cocok Plot Twist/Gaming)",
    "Charon": "Charon — Informatif & Tenang (Cocok Analisis/Podcast)",
    "Aoede": "Aoede — Hangat & Ekspresif (Cocok Lifestyle/IRL)",
    "Zephyr": "Zephyr — Cerah & Cepat (Cocok Hook Singkat)",
}

EDITORIAL_SYSTEM_INSTRUCTION = (
    "You are an editorial short-form host and commentary producer who transforms raw stream "
    "and podcast moments into genuinely original, meaningfully enhanced Instagram Reels, "
    "TikTok, and YouTube Shorts. Your narration NEVER merely repeats or reads the speaker's "
    "lines verbatim—instead you act as an 'Invisible Host' adding fresh perspective, stakes, "
    "curiosity framing, or an analytical takeaway. Keep scripts concise, crisp, natural to "
    "speak aloud, strictly platform-safe for automated moderation, and return strictly valid "
    "JSON matching the schema."
)


class _LLMEditorialItem(BaseModel):
    clip_index: int = Field(..., ge=1, description="1-based index of the clip from the prompt.")
    intro_script: str = Field(
        ...,
        description=(
            "Spoken 1-2 sentence narrator intro commentary (8-18 words, ~2.5-4.5s spoken) "
            "framing WHY this moment matters or what hidden detail to watch for."
        ),
    )
    outro_script: str = Field(
        default="",
        description="Optional short 1-sentence closing question/takeaway (6-12 words).",
    )
    context_badge: str = Field(
        default="BREAKDOWN",
        description="Ultra-short 2-3 word uppercase editorial label (no emojis, <= 22 chars).",
    )
    delivery_style: str = Field(
        default="energetic, curious short-form host with crisp pacing",
        description="Short vocal style direction for TTS synthesis.",
    )


class _LLMEditorialBatchResponse(BaseModel):
    commentaries: list[_LLMEditorialItem] = Field(default_factory=list)


@dataclass(frozen=True)
class TransformativeAudit:
    """Transparent readiness check against Instagram's 'Meaningful Enhancement' standards."""

    score: int
    grade: str
    passed: list[str]
    missing: list[str]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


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


def build_editorial_commentary_prompt(
    clips: list[ClipCandidate],
    *,
    source_title: str,
    creator_name: str = "",
    transcript: Transcript | None = None,
    language: CaptionLanguage = "auto",
    safe_mode: bool = True,
) -> str:
    """Build a batched prompt for generating original host commentary scripts."""
    lang_rules: dict[CaptionLanguage, str] = {
        "auto": (
            "Write `intro_script`, `outro_script`, and `context_badge` in the SAME language as "
            "the clips/video."
        ),
        "en": (
            "Write `intro_script`, `outro_script`, and `context_badge` in crisp, natural "
            "spoken English for a global/US Reels & Shorts audience."
        ),
        "id": (
            "Write `intro_script`, `outro_script`, and `context_badge` in natural, punchy "
            "spoken Bahasa Indonesia (gaya host santai, mengalir, bukan kaku)."
        ),
    }

    header = [
        f"Write original 'Invisible Host' editorial commentary intros for {len(clips)} "
        f"short-form clips from: \"{source_title}\".",
        lang_rules.get(language, lang_rules["auto"]),
    ]
    if creator_name.strip():
        clean_creator = creator_name.strip()
        header.append(
            f'Streamer / Creator: "{clean_creator}". Naturally refer to the streamer by name '
            "in the intro/outro when it flows well."
        )
    header.append(
        "Transformative Commentary Rules:\n"
        "- Return one entry per clip matching its exact `clip_index` (1..N).\n"
        "- `intro_script`: 8 to 18 words (~2.5-4.5s spoken). Give viewers a compelling "
        "editorial angle, context, or tension BEFORE the clip plays (e.g. 'Watch how fast "
        "the mood flips when he realizes what is actually behind that door.' / 'Perhatikan "
        "ekspresinya pas sadar ternyata hadiahnya bukan yang dia kira.').\n"
        "- NEVER just transcribe or repeat the first spoken sentence of the clip!\n"
        "- Write for natural spoken voiceover: NO emojis, NO hashtags, NO markdown, NO URLs.\n"
        "- `outro_script`: short 6-12 word commentary takeaway or debate question.\n"
        "- `context_badge`: 2-3 uppercase words (<= 22 chars, e.g. 'STREAM BREAKDOWN', "
        "'MOMENT ANALYSIS', 'ANALISIS KLIP', 'CEK FAKTA').\n"
        "- `delivery_style`: concise English vocal cue for TTS (e.g. 'curious and upbeat "
        "short-form narrator, crisp pacing')."
    )
    if safe_mode:
        header.append(PLATFORM_SAFE_PROMPT_RULES)

    clip_blocks: list[str] = []
    for idx, clip in enumerate(clips, start=1):
        excerpt = _extract_transcript_excerpt(transcript, clip.start_seconds, clip.end_seconds)
        block = [
            f"Clip #{idx}:",
            f"- Title: {clip.title}",
            f"- Opening moment: {clip.hook_line or clip.title}",
            f"- Editorial reason: {clip.reason}",
            f"- Duration: {clip.duration_seconds:.1f}s",
        ]
        if excerpt:
            block.append(f"- Spoken excerpt: {excerpt}")
        clip_blocks.append("\n".join(block))

    return "\n\n".join(header) + "\n\n" + "\n\n".join(clip_blocks)


def _clean_spoken_script(text: str, *, safe_mode: bool = True) -> str:
    """Clean narration text so TTS never reads hashtags, markdown, or risky moderation words."""
    cleaned = text.replace("*", "").replace("`", "").replace('"', "").strip()
    if safe_mode:
        cleaned = sanitize_platform_safe_text(cleaned)
    return " ".join(cleaned.split())


def generate_editorial_commentary(
    manifest: ClipManifest,
    settings: Settings,
    *,
    only_selected: bool = True,
    skip_existing: bool = False,
    language: CaptionLanguage = "auto",
    safe_mode: bool | None = None,
    clip_indices: list[int] | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    on_batch_complete: Callable[[ClipManifest], None] | None = None,
    retry_delay_seconds: float = 2.0,
) -> ClipManifest:
    """Generate reviewable editorial host commentary scripts for clips in `manifest`."""
    use_safe = settings.safe_social_captions if safe_mode is None else safe_mode
    idx_filter = set(clip_indices) if clip_indices is not None else None
    target_indices = [
        idx
        for idx, clip in enumerate(manifest.candidates)
        if (idx_filter is None or idx in idx_filter)
        and ((not only_selected) or clip.selected or idx_filter is not None)
        and (
            (not skip_existing)
            or clip.editorial_commentary is None
            or not clip.editorial_commentary.intro_script.strip()
        )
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

    batch_size = 8
    updated_candidates = list(manifest.candidates)
    schema = _LLMEditorialBatchResponse.model_json_schema()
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
            f"Menyusun naskah komentar editorial (AI Host) untuk klip "
            f"{start_pos + 1}-{start_pos + len(batch_clips)} dari {len(target_indices)}...",
        )
        prompt = build_editorial_commentary_prompt(
            batch_clips,
            source_title=manifest.source.title,
            creator_name=manifest.source.channel_name or "",
            transcript=transcript,
            language=language,
            safe_mode=use_safe,
        )
        clean_json, active_model = generate_structured_json(
            settings=settings,
            prompt=prompt,
            schema=schema,
            system_instruction=EDITORIAL_SYSTEM_INSTRUCTION,
            active_model=active_model or None,
            client=genai_client,
            retry_delay_seconds=retry_delay_seconds,
            progress_callback=progress_callback,
        )
        if not clean_json.strip():
            continue

        parsed = _LLMEditorialBatchResponse.model_validate_json(clean_json)
        for item in parsed.commentaries:
            local_pos = item.clip_index - 1
            if 0 <= local_pos < len(batch_indices):
                orig_idx = batch_indices[local_pos]
                badge_raw = _clean_spoken_script(item.context_badge, safe_mode=use_safe).upper()
                badge = badge_raw[:24].strip() or "BREAKDOWN"
                commentary = EditorialCommentary(
                    intro_script=_clean_spoken_script(item.intro_script, safe_mode=use_safe),
                    outro_script=_clean_spoken_script(item.outro_script, safe_mode=use_safe),
                    context_badge=badge,
                    delivery_style=item.delivery_style.strip()
                    or "energetic, curious short-form host with crisp pacing",
                    language=language,
                )
                updated_candidates[orig_idx] = updated_candidates[orig_idx].model_copy(
                    update={"editorial_commentary": commentary}
                )

        if on_batch_complete is not None:
            on_batch_complete(manifest.model_copy(update={"candidates": list(updated_candidates)}))

    _notify(progress_callback, "Naskah komentar editorial selesai disusun.")
    return manifest.model_copy(update={"candidates": updated_candidates})


def build_gemini_tts_client(settings: Settings) -> Any:
    """Create a `google.genai.Client` configured for `v1beta` Gemini 3.8 TTS Interactions API."""
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY belum diisi di `.env` — dibutuhkan untuk suara AI (Gemini 3.8 TTS)."
        )
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "google-genai belum terpasang. Jalankan `pip install -e .[dev]` di venv."
        ) from exc
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options={
            "api_version": "v1beta",
            "timeout": 60_000,
            "retry_options": {"attempts": 1},
        },
    )


def probe_audio_duration(audio_path: Path, *, ffprobe_bin: str | None = None) -> float:
    """Return exact duration in seconds of a WAV/MP3/M4A voiceover file."""
    if not audio_path.is_file():
        return 0.0

    # Fast native WAV duration lookup (zero subprocess overhead for Gemini 3.8 TTS WAVs)
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0 and frames > 0:
                    return round(frames / float(rate), 3)
        except Exception:
            pass

    probe_exe = ffprobe_bin or "ffprobe"
    try:
        res = subprocess.run(
            [
                probe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return round(max(0.0, float(res.stdout.strip())), 3)
    except Exception:
        pass
    return 0.0


def synthesize_commentary_audio(
    text: str,
    output_dir: Path,
    settings: Settings,
    *,
    voice: TTSVoiceName = "Puck",
    style: str = "energetic, curious short-form host with crisp pacing",
    client: Any | None = None,
    ffprobe_bin: str | None = None,
    retry_delay_seconds: float = 1.5,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Path, float]:
    """Synthesize spoken voiceover WAV via Gemini 3.8 TTS (`v1beta`) with content-hash caching."""
    cleaned_text = " ".join(text.strip().split())
    if not cleaned_text:
        raise ValueError("Teks naskah voiceover kosong.")

    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{voice}|{style}|{cleaned_text}".encode()).hexdigest()[:14]
    target_wav = output_dir / f"editorial_vo_{voice.lower()}_{digest}.wav"
    if target_wav.is_file() and target_wav.stat().st_size > 100:
        cached_dur = probe_audio_duration(target_wav, ffprobe_bin=ffprobe_bin)
        if cached_dur > 0.1:
            return target_wav, cached_dur

    tts_client = client if client is not None else build_gemini_tts_client(settings)
    models_to_try: list[str] = [settings.gemini_tts_model]
    if (
        settings.gemini_tts_fallback_model
        and settings.gemini_tts_fallback_model not in models_to_try
    ):
        models_to_try.append(settings.gemini_tts_fallback_model)

    last_exc: Exception | None = None
    audio_bytes: bytes | None = None
    for idx, model_name in enumerate(models_to_try):
        try:
            _notify(
                progress_callback,
                f"Menghasilkan audio voiceover ({voice}) dengan `{model_name}`...",
            )
            interaction = tts_client.interactions.create(
                model=model_name,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": cleaned_text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": style or "energetic, crisp short-form narrator",
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": voice}]},
            )
            output_audio = getattr(interaction, "output_audio", None)
            raw_b64 = getattr(output_audio, "data", None) if output_audio is not None else None
            if not raw_b64:
                raise RuntimeError(f"Model TTS `{model_name}` tidak mengembalikan data audio.")
            audio_bytes = base64.b64decode(raw_b64) if isinstance(raw_b64, str) else bytes(raw_b64)
            break
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(models_to_try) and is_transient_api_error(exc):
                _notify(
                    progress_callback,
                    f"TTS `{model_name}` sedang sibuk, beralih ke `{models_to_try[idx + 1]}`...",
                )
                if retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds)
                continue
            raise

    if not audio_bytes:
        raise RuntimeError(f"Gagal membuat audio voiceover TTS: {last_exc}")

    target_wav.write_bytes(audio_bytes)
    dur = probe_audio_duration(target_wav, ffprobe_bin=ffprobe_bin)
    if dur <= 0.0:
        # Rough fallback estimate (~150 wpm -> 2.5 words/sec) if WAV header probe unavailable
        dur = round(max(1.5, len(cleaned_text.split()) / 2.5), 3)
    return target_wav, dur


def select_teaser_window(
    *,
    clip_start: float,
    clip_end: float,
    desired_duration: float,
    excitement_peaks: list[ExcitementPeak] | None = None,
    heatmap: list[HeatmapPoint] | None = None,
) -> tuple[float, float]:
    """Choose the best climax visual teaser `(relative_start, duration)` for a non-linear intro.

    Prefers the highest audio-excitement spike or YouTube Most-Replayed peak after the first 25%
    of the clip so the cold-open previews a genuine high-tension visual moment without spoiling
    the opening frame verbatim.
    """
    clip_dur = max(0.5, clip_end - clip_start)
    teaser_dur = round(max(0.8, min(desired_duration, clip_dur)), 3)
    max_rel_start = max(0.0, clip_dur - teaser_dur)
    if max_rel_start <= 0.05:
        return 0.0, teaser_dur

    min_preferred = min(max_rel_start, max(2.0, clip_dur * 0.25))

    # 1. Strongest audio excitement spike inside [clip_start + min_preferred, clip_end]
    best_peak_rel: float | None = None
    best_peak_score = -1.0
    for peak in excitement_peaks or ():
        if peak.end_time <= clip_start or peak.start_time >= clip_end:
            continue
        rel_center = ((peak.start_time + peak.end_time) * 0.5) - clip_start
        cand_start = max(0.0, min(max_rel_start, rel_center - teaser_dur * 0.45))
        if cand_start >= min_preferred * 0.8 and peak.score > best_peak_score:
            best_peak_score = peak.score
            best_peak_rel = cand_start

    if best_peak_rel is not None:
        return round(best_peak_rel, 3), teaser_dur

    # 2. Highest YouTube heatmap point inside clip
    best_hm_rel: float | None = None
    best_hm_val = -1.0
    for pt in heatmap or ():
        if pt.end_time <= clip_start or pt.start_time >= clip_end:
            continue
        rel_center = ((pt.start_time + pt.end_time) * 0.5) - clip_start
        cand_start = max(0.0, min(max_rel_start, rel_center - teaser_dur * 0.45))
        if cand_start >= min_preferred * 0.8 and pt.value > best_hm_val:
            best_hm_val = pt.value
            best_hm_rel = cand_start

    if best_hm_rel is not None:
        return round(best_hm_rel, 3), teaser_dur

    # 3. Golden-ratio climax window (~58% into the clip)
    fallback_rel = max(0.0, min(max_rel_start, clip_dur * 0.58 - teaser_dur * 0.5))
    return round(fallback_rel, 3), teaser_dur


def evaluate_transformative_readiness(
    options: RenderOptions,
    *,
    candidate: ClipCandidate | None = None,
) -> TransformativeAudit:
    """Evaluate how well current Studio settings meet Instagram's 'Meaningful Enhancement' bar."""
    score = 0
    passed: list[str] = []
    missing: list[str] = []

    is_narrated_story = options.render_mode == "narrated_story"
    has_vo = (
        (is_narrated_story and options.story_enable_tts)
        or options.voiceover_source == "ai_tts"
        or (
            options.voiceover_source == "custom_file"
            and options.voiceover_custom_path is not None
            and options.voiceover_custom_path.is_file()
        )
    )
    has_script = bool(
        candidate is not None
        and candidate.editorial_commentary is not None
        and candidate.editorial_commentary.intro_script.strip()
    )

    if has_vo:
        score += 35
        if is_narrated_story and options.story_enable_tts:
            label = "Narasi Suara Menyeluruh AI Host (Gemini 3.8 TTS · Multi-Beat)"
        elif options.voiceover_source == "ai_tts":
            label = "Voiceover Komentar AI Host (Gemini 3.8 TTS)"
        else:
            label = "Voiceover Komentar Suara Asli (Custom Audio)"
        if has_script and options.voiceover_source == "ai_tts" and not is_narrated_story:
            label += " + Naskah siap"
        passed.append(label)
    else:
        missing.append(
            "Aktifkan Voiceover Komentar (+35) — sinyal terkuat Instagram "
            "untuk konten transformatif"
        )

    if is_narrated_story:
        score += 20
        passed.append(
            "Format Narrated Breakdown / Multi-Clip Story (Narasi Menyeluruh + Multi-Klip)"
        )
    elif has_vo and options.editorial_intro_mode == "cold_open":
        score += 20
        passed.append("Struktur Non-Linear: Cold-Open Teaser Klimaks + Ducking Audio")
    elif has_vo:
        score += 10
        passed.append("Audio Ducking Komentar di Awal Klip")
        missing.append("Gunakan 'Cold-Open Teaser Klimaks' (+10) untuk struktur non-linear")
    else:
        missing.append("Struktur Non-Linear Cold-Open (+20) — aktif saat Voiceover digunakan")

    if options.enable_dynamic_zoom or options.enable_face_tracking or options.enable_dead_air_cut:
        score += 15
        parts: list[str] = []
        if options.enable_dead_air_cut:
            parts.append("Dead-Air & Filler Jump-Cuts")
        if options.enable_dynamic_zoom:
            zoom_pct = int(round((options.dynamic_zoom_scale - 1) * 100))
            parts.append(f"Dynamic Punch-In Zoom ({zoom_pct}%)")
        if options.enable_face_tracking:
            parts.append("YuNet Face-Tracking")
        passed.append("Pacing Visual Dinamis: " + " + ".join(parts))
    else:
        missing.append("Aktifkan Dead-Air Jump-Cut, Dynamic Zoom, atau Face-Tracking (+15)")

    if options.show_progress_bar or options.show_editorial_badge or options.show_opening_hook:
        editorial_layers = sum(
            [
                bool(options.show_progress_bar),
                bool(options.show_editorial_badge),
                bool(options.show_opening_hook),
            ]
        )
        pts = 15 if editorial_layers >= 2 else 8
        score += pts
        passed.append(f"Lapisan Grafis Editorial aktif ({editorial_layers}/3 elemen)")
        if editorial_layers < 2:
            missing.append("Tambahkan Progress Bar & Badge Editorial (+7)")
    else:
        missing.append("Aktifkan Progress Bar, Badge Editorial, atau Hook Pill (+15)")

    is_clean_native = options.layout in {"vertical_crop", "vertical_split", "square_crop"}
    has_audio_prod = (
        options.bgm_enabled or options.hook_sfx_enabled or options.outro_sfx_enabled or has_vo
    )
    if is_clean_native and has_audio_prod:
        score += 15
        passed.append("Framing Native 9:16 Tanpa Border Statis + Lapisan Produksi Audio")
    elif is_clean_native:
        score += 8
        passed.append("Framing Native 9:16 Bersih (tanpa bar blur statis)")
        missing.append("Tambahkan BGM halus / Hook SFX (+7) untuk lapisan audio orisinal")
    else:
        missing.append(
            "Gunakan layout `vertical_crop` / `vertical_split` "
            "(hindari `vertical_blur` statis) (+15)"
        )

    score = min(100, score)
    if score >= 85:
        grade = "Sangat Kuat (IG Reels Editorial Ready)"
    elif score >= 65:
        grade = "Cukup Kuat (Disarankan Tambah Voiceover/Cold-Open)"
    elif score >= 40:
        grade = "Sedang (Masih Berisiko Dinilai Reupload Ringan)"
    else:
        grade = "Rendah (Rentan Flag Unoriginal Content di IG)"

    return TransformativeAudit(score=score, grade=grade, passed=passed, missing=missing)
