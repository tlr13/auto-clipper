"""Manual timestamp parsing, manifest creation, and clip-slice auto-title generation."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.audio_ai import (
    ClipTitleMetadata,
    generate_clip_metadata_from_audio,
    generate_clip_metadata_from_transcript,
    heuristic_title_from_transcript,
)
from auto_clipper.config import Settings
from auto_clipper.gdrive import ingest_google_drive, is_google_drive_url
from auto_clipper.ingest import (
    _find_cached_video,
    download_audio_section,
    fetch_video_metadata,
    ingest_local_file,
)
from auto_clipper.models import (
    CaptionLanguage,
    ClipCandidate,
    ClipManifest,
    ManualClipSpec,
    SourceType,
    Transcript,
    format_timestamp,
)
from auto_clipper.transcribe import transcribe_clip_slice

ProgressCallback = Callable[[str], None]

_HMS_WORDS_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)\s*h)?"
    r"(?:\s*(?P<m>\d+(?:\.\d+)?)\s*m)?"
    r"(?:\s*(?P<s>\d+(?:\.\d+)?)\s*s)?$",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(r"^\d+(?:[.,]\d+)?$")
_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_TS_TOKEN = (
    r"(?:\d{1,3}:\d{1,2}(?::\d{1,2})?(?:[.,]\d+)?"
    r"|\d+(?:\.\d+)?h(?:\d+(?:\.\d+)?m)?(?:\d+(?:\.\d+)?s)?"
    r"|\d+(?:\.\d+)?m(?:\d+(?:\.\d+)?s)?"
    r"|\d+(?:[.,]\d+)?s?)"
)
_RANGE_LINE_RE = re.compile(
    rf"^(?P<start>{_TS_TOKEN})\s*"
    rf"(?:-|–|—|->|=>|~|\bto\b|\bsampai\b|\bs/d\b|\bsd\b)\s*"
    rf"(?P<end>{_TS_TOKEN})"
    rf"(?:\s*(?:\||;|,|:)?\s*(?P<rest>.*))?$",
    re.IGNORECASE,
)


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def parse_timestamp_to_seconds(raw: str) -> float:
    """Parse flexible timestamp strings (`HH:MM:SS`, `MM:SS`, `1h2m3s`, or seconds) into floats."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Timestamp tidak boleh kosong.")

    # 1. Colon-separated HH:MM:SS(.ms) or MM:SS(.ms)
    if ":" in cleaned:
        parts = [p.strip() for p in cleaned.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Format timestamp tidak valid: '{raw}' (gunakan MM:SS atau HH:MM:SS)."
            )
        try:
            nums = [float(p.replace(",", ".")) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Format angka timestamp tidak valid: '{raw}'.") from exc
        if any(n < 0 for n in nums):
            raise ValueError(f"Timestamp tidak boleh negatif: '{raw}'.")
        if len(nums) == 2:
            minutes, seconds = nums
            if seconds >= 60:
                raise ValueError(f"Detik harus < 60 pada format MM:SS: '{raw}'.")
            return round(minutes * 60.0 + seconds, 3)
        hours, minutes, seconds = nums
        if minutes >= 60 or seconds >= 60:
            raise ValueError(f"Menit dan detik harus < 60 pada format HH:MM:SS: '{raw}'.")
        return round(hours * 3600.0 + minutes * 60.0 + seconds, 3)

    # 2. Plain numeric seconds (e.g. "95" or "95.5" or "95,5")
    if _NUMERIC_RE.match(cleaned):
        return round(float(cleaned.replace(",", ".")), 3)

    # 3. Unit format (e.g. "1h23m10s", "23m10s", "45s")
    match = _HMS_WORDS_RE.match(cleaned)
    if match and any(match.group(k) is not None for k in ("h", "m", "s")):
        hours = float(match.group("h") or 0.0)
        minutes = float(match.group("m") or 0.0)
        seconds = float(match.group("s") or 0.0)
        return round(hours * 3600.0 + minutes * 60.0 + seconds, 3)

    raise ValueError(
        f"Format timestamp tidak dikenali: '{raw}'. "
        "Contoh valid: `01:23:10`, `15:30`, `90`, `1h5m20s`."
    )


def parse_manual_clip_lines(raw_text: str) -> list[ManualClipSpec]:
    """Parse multi-line quick-paste timestamp entries into `ManualClipSpec` objects.

    Supported examples (one per line; blank lines & `#` comments ignored):
    - `01:23:10 - 01:23:55`
    - `01:23:10 - 01:23:55 | Jumpscare paling parah`
    - `01:23:10 - 01:23:55 | Jumpscare paling parah | Wait what was that?!`
    - `15:30 - 16:15 Plot twist ending`
    - `1. 1h02m10s -> 1h02m55s ; Momen epic`
    """
    specs: list[ManualClipSpec] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        body = _LINE_PREFIX_RE.sub("", stripped)
        match = _RANGE_LINE_RE.match(body)
        if not match:
            raise ValueError(
                f"Baris {line_no} tidak bisa dibaca: '{stripped}'. "
                "Gunakan format seperti `01:23:10 - 01:23:55` atau "
                "`01:23:10 - 01:23:55 | Judul Klip`."
            )

        try:
            start_s = parse_timestamp_to_seconds(match.group("start"))
            end_s = parse_timestamp_to_seconds(match.group("end"))
        except ValueError as exc:
            raise ValueError(f"Baris {line_no}: {exc}") from exc

        if end_s <= start_s:
            raise ValueError(
                f"Baris {line_no}: waktu selesai ({match.group('end')}) harus lebih besar "
                f"dari waktu mulai ({match.group('start')})."
            )

        rest = (match.group("rest") or "").strip()
        title = ""
        hook_line = ""
        if rest:
            if "|" in rest:
                parts = [p.strip() for p in rest.split("|")]
                title = parts[0]
                hook_line = parts[1] if len(parts) > 1 else ""
            else:
                title = rest

        specs.append(
            ManualClipSpec(
                start_seconds=start_s,
                end_seconds=end_s,
                title=title,
                hook_line=hook_line,
            )
        )

    if not specs:
        raise ValueError("Belum ada rentang timestamp yang diisi.")
    return specs


def build_manual_candidate(
    spec: ManualClipSpec,
    *,
    index: int = 1,
    auto_title_when_blank: bool = True,
    duration_limit: float | None = None,
) -> ClipCandidate:
    """Convert a validated `ManualClipSpec` into a Studio-ready `ClipCandidate`."""
    start_s = max(0.0, float(spec.start_seconds))
    end_s = float(spec.end_seconds)

    if duration_limit is not None and duration_limit > 0:
        if start_s >= duration_limit:
            raise ValueError(
                f"Timestamp mulai klip #{index} ({format_timestamp(start_s)}) melebihi "
                f"durasi video ({format_timestamp(duration_limit)})."
            )
        end_s = min(end_s, float(duration_limit))
        if end_s <= start_s:
            raise ValueError(
                f"Rentang klip #{index} tidak valid setelah disesuaikan dengan durasi video "
                f"({format_timestamp(duration_limit)})."
            )

    clean_title = spec.title.strip()
    is_blank_title = not clean_title
    placeholder = f"Klip Manual #{index} ({format_timestamp(start_s)} - {format_timestamp(end_s)})"
    title = clean_title or placeholder
    needs_auto = bool(is_blank_title and auto_title_when_blank)

    default_reason = (
        "Judul & hook akan dibuat otomatis dari potongan klip ini."
        if needs_auto
        else "Klip dipilih manual berdasarkan timestamp."
    )
    return ClipCandidate(
        title=title,
        hook_line=spec.hook_line.strip(),
        start_seconds=round(start_s, 3),
        end_seconds=round(end_s, 3),
        reason=spec.reason.strip() or default_reason,
        hook_score=9,
        retention_score=9,
        completeness_score=9,
        selected=True,
        is_manual=True,
        needs_auto_title=needs_auto,
    )


def _extract_excerpt_from_transcript(
    transcript: Transcript | None,
    start_seconds: float,
    end_seconds: float,
) -> str:
    """Return spoken text overlapping `[start_seconds, end_seconds]`."""
    if transcript is None or not transcript.segments:
        return ""
    lines = [
        seg.text.strip()
        for seg in transcript.segments
        if seg.end > start_seconds and seg.start < end_seconds and seg.text.strip()
    ]
    return " ".join(lines).strip()


def merge_transcript_segments(transcript_path: Path, new_transcript: Transcript) -> Transcript:
    """Merge a clip-level transcript slice into `transcript_path` without losing other clips."""
    if not new_transcript.segments:
        if transcript_path.is_file():
            try:
                return Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return new_transcript

    slice_start = min(seg.start for seg in new_transcript.segments)
    slice_end = max(seg.end for seg in new_transcript.segments)

    existing_segments = []
    existing_lang = new_transcript.language or "auto"
    if transcript_path.is_file():
        try:
            existing = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
            existing_lang = existing.language or existing_lang
            existing_segments = [
                seg
                for seg in existing.segments
                if seg.end <= slice_start or seg.start >= slice_end
            ]
        except Exception:
            existing_segments = []

    merged_segments = sorted([*existing_segments, *new_transcript.segments], key=lambda s: s.start)
    merged = Transcript(language=existing_lang, segments=merged_segments)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(merged.model_dump_json(indent=2), encoding="utf-8")
    return merged


def auto_fill_clip_title_from_media(
    candidate: ClipCandidate,
    media_path: Path | None,
    cut_start: float,
    cut_end: float,
    settings: Settings,
    *,
    source_title: str = "",
    creator_name: str = "",
    existing_transcript: Transcript | None = None,
    language: CaptionLanguage = "auto",
    safe_mode: bool | None = None,
    include_transcript: bool = True,
    include_english_translation: bool = False,
    ffmpeg_bin: str | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[ClipCandidate, Transcript | None]:
    """Generate `title`, `hook_line`, and `reason` for one clip from its audio or transcript.

    Priority chain:
    1. If `existing_transcript` already has spoken text AND we don't need fresh audio subtitles
       and an LLM is configured -> fast text-only LLM call (~80 tokens).
    2. Else if `media_path` exists AND Gemini is configured -> single Gemini Multimodal Audio call
       (returns title, hook, reason, AND optional synced transcript + translation).
    3. Else if `media_path` exists -> local Whisper slice transcription -> text LLM (if configured)
       or 0-token offline heuristic fallback.
    """
    use_safe = settings.safe_social_captions if safe_mode is None else safe_mode
    llm_ready = settings.is_llm_configured()
    excerpt = _extract_excerpt_from_transcript(
        existing_transcript,
        candidate.start_seconds,
        candidate.end_seconds,
    )
    fallback_title = candidate.title

    generated_transcript: Transcript | None = None
    meta: ClipTitleMetadata | None = None

    # Fast path: transcript already available and we don't need fresh multimodal subtitles
    if excerpt and llm_ready and not (include_transcript and include_english_translation):
        try:
            meta = generate_clip_metadata_from_transcript(
                excerpt,
                settings,
                source_title=source_title,
                creator_name=creator_name,
                duration_seconds=candidate.duration_seconds,
                language=language,
                safe_mode=use_safe,
                fallback_title=fallback_title,
                client=client,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            _notify(
                progress_callback,
                f"Auto-judul dari transkrip gagal ({exc}), mencoba fallback...",
            )

    # Direct Multimodal Audio path (Gemini listens directly to the 15-90s clip!)
    if (
        meta is None
        and media_path is not None
        and media_path.is_file()
        and settings.llm_provider == "gemini"
        and llm_ready
    ):
        try:
            meta, audio_tr = generate_clip_metadata_from_audio(
                media_path,
                cut_start,
                cut_end,
                settings,
                source_title=source_title,
                creator_name=creator_name,
                language=language,
                safe_mode=use_safe,
                include_transcript=include_transcript,
                include_english_translation=include_english_translation,
                time_offset_seconds=candidate.start_seconds,
                fallback_title=fallback_title,
                ffmpeg_bin=ffmpeg_bin,
                client=client,
                progress_callback=progress_callback,
            )
            if audio_tr.segments:
                generated_transcript = audio_tr
        except Exception as exc:
            _notify(
                progress_callback,
                f"Auto-judul Gemini Audio gagal ({exc}), beralih ke Whisper...",
            )

    # Local Whisper + LLM / offline heuristic fallback
    if meta is None:
        working_transcript = existing_transcript
        if not excerpt and media_path is not None and media_path.is_file():
            try:
                whisper_tr = transcribe_clip_slice(
                    media_path,
                    cut_start,
                    cut_end,
                    settings,
                    time_offset_seconds=candidate.start_seconds,
                    ffmpeg_bin=ffmpeg_bin,
                    progress_callback=progress_callback,
                )
                if whisper_tr.segments:
                    working_transcript = whisper_tr
                    generated_transcript = whisper_tr
                    excerpt = _extract_excerpt_from_transcript(
                        whisper_tr,
                        candidate.start_seconds,
                        candidate.end_seconds,
                    )
            except Exception as exc:
                _notify(progress_callback, f"Whisper lokal untuk auto-judul gagal: {exc}")

        if excerpt and llm_ready:
            try:
                meta = generate_clip_metadata_from_transcript(
                    excerpt,
                    settings,
                    source_title=source_title,
                    creator_name=creator_name,
                    duration_seconds=candidate.duration_seconds,
                    language=language,
                    safe_mode=use_safe,
                    fallback_title=fallback_title,
                    client=client,
                    progress_callback=progress_callback,
                )
            except Exception:
                meta = None

        if meta is None:
            meta = heuristic_title_from_transcript(
                working_transcript,
                candidate.start_seconds,
                candidate.end_seconds,
                safe_mode=use_safe,
                fallback_title=fallback_title,
            )

    updated = candidate.model_copy(
        update={
            "title": meta.title or candidate.title,
            "hook_line": candidate.hook_line.strip() or meta.hook_line,
            "reason": meta.reason or candidate.reason,
            "needs_auto_title": False,
        }
    )
    return updated, generated_transcript


def populate_manual_clip_titles(
    manifest: ClipManifest,
    settings: Settings | None = None,
    *,
    clip_indices: list[int] | None = None,
    manifest_path: Path | None = None,
    language: CaptionLanguage = "auto",
    safe_mode: bool | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ClipManifest:
    """Auto-generate titles & hooks for blank-titled (or selected) clips in `manifest`.

    For remote YouTube/Twitch/Kick URLs without a cached local file, downloads ONLY a tiny
    audio slice per target clip (~0.5 MB) and cleans it up immediately afterwards.
    """
    cfg = settings or Settings.load()
    cfg.ensure_directories()
    cookies_file = cfg.resolve_cookies_file()
    ffmpeg_exe = cfg.resolve_ffmpeg_bin()

    if clip_indices is not None:
        idx_set = set(clip_indices)
        targets = [i for i in range(len(manifest.candidates)) if i in idx_set]
    else:
        targets = [i for i, c in enumerate(manifest.candidates) if c.needs_auto_title]

    if not targets:
        return manifest

    existing_transcript: Transcript | None = None
    if manifest.transcript_path.is_file():
        try:
            existing_transcript = Transcript.model_validate_json(
                manifest.transcript_path.read_text(encoding="utf-8")
            )
        except Exception:
            existing_transcript = None

    stem = manifest.source.video_id or manifest.source.local_path.stem
    cached_full = (
        _find_cached_video(cfg.inputs_dir, stem)
        if manifest.source.is_audio_only
        else None
    )

    updated_candidates = list(manifest.candidates)
    for order_no, cand_idx in enumerate(targets, start=1):
        clip = updated_candidates[cand_idx]
        _notify(
            progress_callback,
            f"Membuat judul otomatis {order_no}/{len(targets)} untuk klip #{cand_idx + 1} "
            f"({format_timestamp(clip.start_seconds)} - {format_timestamp(clip.end_seconds)})...",
        )

        temp_audio: Path | None = None
        try:
            excerpt = _extract_excerpt_from_transcript(
                existing_transcript,
                clip.start_seconds,
                clip.end_seconds,
            )
            media_path: Path | None = None
            cut_start = clip.start_seconds
            cut_end = clip.end_seconds

            if excerpt and cfg.is_llm_configured():
                media_path = None
            elif cached_full is not None and cached_full.is_file():
                media_path = cached_full
            elif manifest.source.local_path.is_file():
                media_path = manifest.source.local_path
            elif manifest.source.source_type == "youtube":
                temp_audio, offset_s = download_audio_section(
                    manifest.source.original_input,
                    clip.start_seconds,
                    clip.end_seconds,
                    cfg.temp_dir,
                    section_stem=f"{stem}_autotitle_{cand_idx + 1:02d}",
                    video_duration=manifest.source.duration_seconds,
                    ffmpeg_bin=cfg.ffmpeg_bin,
                    cookies_file=cookies_file,
                    progress_callback=progress_callback,
                )
                media_path = temp_audio
                cut_start = max(0.0, clip.start_seconds - offset_s)
                cut_end = max(cut_start + 0.5, clip.end_seconds - offset_s)

            filled_clip, clip_tr = auto_fill_clip_title_from_media(
                clip,
                media_path,
                cut_start,
                cut_end,
                cfg,
                source_title=manifest.source.title,
                creator_name=manifest.source.channel_name or "",
                existing_transcript=existing_transcript,
                language=language,
                safe_mode=safe_mode,
                include_transcript=True,
                include_english_translation=False,
                ffmpeg_bin=ffmpeg_exe,
                client=client,
                progress_callback=progress_callback,
            )
            updated_candidates[cand_idx] = filled_clip

            if clip_tr is not None and clip_tr.segments:
                existing_transcript = merge_transcript_segments(manifest.transcript_path, clip_tr)
        except Exception as exc:
            _notify(
                progress_callback,
                f"Auto-judul klip #{cand_idx + 1} ditunda ({exc}); "
                "akan dicoba otomatis saat Render.",
            )
        finally:
            if temp_audio is not None and temp_audio.exists():
                try:
                    temp_audio.unlink()
                except OSError:
                    pass

    updated_manifest = manifest.model_copy(update={"candidates": updated_candidates})
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(updated_manifest.model_dump_json(indent=2), encoding="utf-8")
    return updated_manifest


def create_manual_manifest(
    source_input: str,
    source_type: SourceType,
    specs: list[ManualClipSpec],
    settings: Settings | None = None,
    *,
    auto_title_when_blank: bool = True,
    auto_title_now: bool = True,
    title_language: CaptionLanguage = "auto",
    safe_mode: bool | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[ClipManifest, Path]:
    """Create a Stage 1 `ClipManifest` directly from user timestamps (no full VOD AI scan)."""
    if not specs:
        raise ValueError("Minimal harus ada 1 rentang timestamp untuk dibuat klip manual.")

    cfg = settings or Settings.load()
    cfg.ensure_directories()
    cookies_file = cfg.resolve_cookies_file()

    effective_source_type: SourceType = source_type
    if source_type == "youtube" and is_google_drive_url(source_input):
        effective_source_type = "gdrive"

    if effective_source_type == "gdrive":
        source = ingest_google_drive(
            source_input,
            cfg.inputs_dir,
            ffmpeg_bin=cfg.ffmpeg_bin,
            ffprobe_bin=cfg.resolve_ffprobe_bin(),
            progress_callback=progress_callback,
        )
        source = source.model_copy(update={"transcript_source": "manual"})
    elif effective_source_type == "youtube":
        source = fetch_video_metadata(
            source_input,
            cfg.inputs_dir,
            ffmpeg_bin=cfg.ffmpeg_bin,
            cookies_file=cookies_file,
            progress_callback=progress_callback,
        )
    else:
        source = ingest_local_file(
            Path(source_input),
            cfg.inputs_dir,
            ffprobe_bin=cfg.resolve_ffprobe_bin(),
            progress_callback=progress_callback,
        )
        source = source.model_copy(update={"transcript_source": "manual"})

    candidates = [
        build_manual_candidate(
            spec,
            index=idx,
            auto_title_when_blank=auto_title_when_blank,
            duration_limit=source.duration_seconds,
        )
        for idx, spec in enumerate(specs, start=1)
    ]

    cache_stem = source.video_id or source.local_path.stem
    existing_full_transcript = cfg.transcripts_dir / f"{cache_stem}.json"
    transcript_path = (
        existing_full_transcript
        if existing_full_transcript.is_file()
        else (cfg.transcripts_dir / f"{cache_stem}_manual.json")
    )
    manifest_path = cfg.manifests_dir / f"{cache_stem}_manual.manifest.json"

    manifest = ClipManifest(
        source=source,
        transcript_path=transcript_path,
        moment_mix="balanced",
        candidates=candidates,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    _notify(
        progress_callback,
        f"Manifest manual tersimpan ({len(candidates)} klip): {manifest_path.name}",
    )

    if auto_title_now and any(c.needs_auto_title for c in manifest.candidates):
        manifest = populate_manual_clip_titles(
            manifest,
            cfg,
            manifest_path=manifest_path,
            language=title_language,
            safe_mode=safe_mode,
            client=client,
            progress_callback=progress_callback,
        )

    return manifest, manifest_path


def append_manual_clips_to_manifest(
    manifest: ClipManifest,
    specs: list[ManualClipSpec],
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
    auto_title_when_blank: bool = True,
    auto_title_now: bool = True,
    title_language: CaptionLanguage = "auto",
    safe_mode: bool | None = None,
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ClipManifest:
    """Append manual timestamp clips into an existing manifest and optionally auto-title them."""
    if not specs:
        return manifest

    cfg = settings or Settings.load()
    start_index = len(manifest.candidates) + 1
    new_candidates = [
        build_manual_candidate(
            spec,
            index=start_index + offset,
            auto_title_when_blank=auto_title_when_blank,
            duration_limit=manifest.source.duration_seconds,
        )
        for offset, spec in enumerate(specs)
    ]
    new_indices = list(
        range(len(manifest.candidates), len(manifest.candidates) + len(new_candidates))
    )
    updated = manifest.model_copy(
        update={"candidates": [*manifest.candidates, *new_candidates]}
    )
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")

    if auto_title_now and any(updated.candidates[i].needs_auto_title for i in new_indices):
        updated = populate_manual_clip_titles(
            updated,
            cfg,
            clip_indices=[i for i in new_indices if updated.candidates[i].needs_auto_title],
            manifest_path=manifest_path,
            language=title_language,
            safe_mode=safe_mode,
            client=client,
            progress_callback=progress_callback,
        )
    return updated
