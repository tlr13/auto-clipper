"""End-to-end Auto Clipper pipeline with audio-first discovery & manifest-first rendering."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.analyze import select_clips
from auto_clipper.captions_yt import fetch_youtube_captions
from auto_clipper.config import Settings
from auto_clipper.cutter import (
    cut_clips,
    cut_single_clip,
    ensure_ffmpeg_available,
    sanitize_filename,
)
from auto_clipper.encoders import detect_video_encoder
from auto_clipper.excitement import analyze_audio_excitement
from auto_clipper.ingest import (
    _find_cached_video,
    download_video_section,
    ingest_local_file,
    ingest_youtube,
)
from auto_clipper.models import (
    ClipManifest,
    MomentMix,
    PipelineResult,
    RenderedClip,
    RenderOptions,
    SourceType,
    Transcript,
)
from auto_clipper.postprocess import deduplicate_and_rank_clips, snap_and_pad_clip
from auto_clipper.social import save_caption_sidecar
from auto_clipper.transcribe import transcribe_video

ProgressCallback = Callable[[str], None]


def _notify(cb: ProgressCallback | None, message: str) -> None:
    if cb is not None:
        cb(message)


def list_manifests(settings: Settings | None = None) -> list[Path]:
    """Return saved manifest JSON files sorted newest first."""
    cfg = settings or Settings.load()
    if not cfg.manifests_dir.exists():
        return []
    return sorted(
        cfg.manifests_dir.glob("*.manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def load_manifest(manifest_path: Path) -> ClipManifest:
    """Load a `ClipManifest` from disk."""
    return ClipManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def save_manifest(manifest: ClipManifest, manifest_path: Path) -> Path:
    """Persist a `ClipManifest` JSON to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def discover_clips(
    source_input: str,
    source_type: SourceType,
    settings: Settings | None = None,
    *,
    force_retranscribe: bool = False,
    moment_mix: MomentMix | None = None,
    min_clip_seconds: int | None = None,
    max_clip_seconds: int | None = None,
    max_clips: int | None = None,
    gemini_client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[ClipManifest, Path]:
    """Stage 1 (Discover): audio-first ingest -> fast captions/Whisper -> excitement -> Gemini."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    active_mix: MomentMix = moment_mix or (
        cfg.default_moment_mix  # type: ignore[assignment]
        if cfg.default_moment_mix in {"balanced", "action", "dialogue"}
        else "balanced"
    )

    if source_type == "youtube":
        source = ingest_youtube(
            source_input,
            cfg.inputs_dir,
            audio_only=cfg.audio_first_youtube,
            ffmpeg_bin=cfg.ffmpeg_bin,
            progress_callback=progress_callback,
        )
    else:
        source = ingest_local_file(
            Path(source_input),
            cfg.inputs_dir,
            ffprobe_bin=cfg.resolve_ffprobe_bin(),
            progress_callback=progress_callback,
        )

    cache_stem = source.video_id or source.local_path.stem
    transcript_path = cfg.transcripts_dir / f"{cache_stem}.json"

    # Optional audio excitement analysis (loudness jumps + raised voice 2-4 kHz)
    if cfg.enable_audio_excitement and not source.excitement_peaks:
        peaks = analyze_audio_excitement(
            source.local_path,
            cfg,
            progress_callback=progress_callback,
        )
        if peaks:
            source = source.model_copy(update={"excitement_peaks": peaks})

    if transcript_path.is_file() and not force_retranscribe:
        _notify(progress_callback, f"Memuat transkrip dari cache: {transcript_path.name}")
        transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
        source = source.model_copy(update={"transcript_source": "cache"})
    else:
        transcript: Transcript | None = None
        if source_type == "youtube" and cfg.prefer_youtube_captions:
            transcript = fetch_youtube_captions(
                source_input,
                cfg.temp_dir,
                video_id=source.video_id,
                ffmpeg_bin=cfg.ffmpeg_bin,
                progress_callback=progress_callback,
            )
            if transcript is not None:
                source = source.model_copy(update={"transcript_source": "youtube_captions"})

        if transcript is None:
            transcript = transcribe_video(
                source.local_path,
                cfg,
                progress_callback=progress_callback,
            )
            source = source.model_copy(update={"transcript_source": "whisper"})

        transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    min_dur = min_clip_seconds or cfg.default_min_clip_seconds
    max_dur = max_clip_seconds or cfg.default_max_clip_seconds
    target_max = max_clips or cfg.default_max_clips

    raw_candidates = select_clips(
        transcript,
        cfg,
        video_source=source,
        moment_mix=active_mix,
        max_clips=target_max,
        min_duration_seconds=min_dur,
        max_duration_seconds=max_dur,
        client=gemini_client,
        progress_callback=progress_callback,
    )

    _notify(progress_callback, "Menjalankan boundary snapping, padding, dan deduplikasi klip...")
    snapped = [
        snap_and_pad_clip(
            candidate,
            transcript,
            pad_start=cfg.clip_pad_start_seconds,
            pad_end=cfg.clip_pad_end_seconds,
            video_duration=source.duration_seconds,
        )
        for candidate in raw_candidates
    ]
    final_candidates = deduplicate_and_rank_clips(
        snapped,
        min_duration=min_dur,
        max_duration=max_dur,
        max_clips=target_max,
        heatmap=source.heatmap,
        excitement_peaks=source.excitement_peaks,
        moment_mix=active_mix,
    )

    manifest = ClipManifest(
        source=source,
        transcript_path=transcript_path,
        moment_mix=active_mix,
        candidates=final_candidates,
    )
    manifest_path = cfg.manifests_dir / f"{cache_stem}.manifest.json"
    save_manifest(manifest, manifest_path)
    _notify(
        progress_callback,
        f"Manifest tersimpan ({len(final_candidates)} klip terbaik): {manifest_path.name}",
    )
    return manifest, manifest_path


def render_manifest(
    manifest: ClipManifest,
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
    render_options: RenderOptions | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Stage 2 (Render): cut approved clips (downloading only chosen sections if audio-first)."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    if manifest_path is not None:
        save_manifest(manifest, manifest_path)

    selected_candidates = [clip for clip in manifest.candidates if clip.selected]
    if not selected_candidates:
        return PipelineResult(
            source=manifest.source,
            transcript_path=manifest.transcript_path,
            manifest_path=manifest_path,
            clips=[],
        )

    options = render_options or RenderOptions()
    has_advanced_fx = (
        options.layout != "original"
        or options.caption_style != "none"
        or options.show_opening_hook
    )

    # Fast path for standard full-video cutting without Paket 3 visual filters
    if not manifest.source.is_audio_only and not has_advanced_fx:
        rendered_clips = cut_clips(
            manifest.source.local_path,
            selected_candidates,
            cfg.outputs_dir,
            cfg,
            progress_callback=progress_callback,
        )
        for rendered in rendered_clips:
            save_caption_sidecar(rendered.output_path, rendered.candidate)
        return PipelineResult(
            source=manifest.source,
            transcript_path=manifest.transcript_path,
            manifest_path=manifest_path,
            clips=rendered_clips,
        )

    # Audio-first partial section download OR advanced 9:16 + captions rendering
    ffmpeg_exe = ensure_ffmpeg_available(cfg)
    encoder_spec = detect_video_encoder(ffmpeg_exe, prefer_hardware=cfg.use_hardware_encoder)
    _notify(
        progress_callback,
        f"Encoder FFmpeg aktif: `{encoder_spec.name}` "
        f"({'GPU hardware' if encoder_spec.is_hardware else 'CPU'})",
    )

    transcript: Transcript | None = None
    if options.caption_style != "none" and manifest.transcript_path.is_file():
        transcript = Transcript.model_validate_json(
            manifest.transcript_path.read_text(encoding="utf-8")
        )

    stem = manifest.source.video_id or manifest.source.local_path.stem
    rendered_clips: list[RenderedClip] = []
    cached_full_video = (
        _find_cached_video(cfg.inputs_dir, stem)
        if manifest.source.is_audio_only
        else None
    )
    full_fallback_path: Path | None = cached_full_video

    for idx, candidate in enumerate(selected_candidates, start=1):
        slug = sanitize_filename(candidate.title)
        suffix = f"_{options.layout}" if options.layout != "original" else ""
        output_path = cfg.outputs_dir / f"{stem}_clip{idx:02d}_{slug}{suffix}.mp4"

        temp_section: Path | None = None
        temp_ass: Path | None = None
        try:
            if full_fallback_path is not None:
                source_video = full_fallback_path
                cut_start = candidate.start_seconds
                cut_end = candidate.end_seconds
            elif manifest.source.is_audio_only and manifest.source.source_type == "youtube":
                try:
                    temp_section, section_offset = download_video_section(
                        manifest.source.original_input,
                        candidate.start_seconds,
                        candidate.end_seconds,
                        cfg.temp_dir,
                        section_stem=f"{stem}_sec{idx:02d}",
                        video_duration=manifest.source.duration_seconds,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                        progress_callback=progress_callback,
                    )
                    source_video = temp_section
                    cut_start = max(0.0, candidate.start_seconds - section_offset)
                    cut_end = max(cut_start + 0.5, candidate.end_seconds - section_offset)
                except Exception:
                    if full_fallback_path is None:
                        _notify(
                            progress_callback,
                            "Unduh potongan parsial tidak didukung sumber ini, "
                            "mengunduh video penuh sebagai fallback...",
                        )
                        full_src = ingest_youtube(
                            manifest.source.original_input,
                            cfg.inputs_dir,
                            audio_only=False,
                            ffmpeg_bin=cfg.ffmpeg_bin,
                            progress_callback=progress_callback,
                        )
                        full_fallback_path = full_src.local_path
                    source_video = full_fallback_path
                    cut_start = candidate.start_seconds
                    cut_end = candidate.end_seconds
            else:
                source_video = manifest.source.local_path
                cut_start = candidate.start_seconds
                cut_end = candidate.end_seconds

            video_filter: str | None = None
            filter_complex: str | None = None
            map_label = "[vout]"
            if has_advanced_fx:
                from auto_clipper.styling import build_render_filters

                filter_complex, video_filter, map_label, temp_ass = build_render_filters(
                    candidate=candidate,
                    options=options,
                    transcript=transcript,
                    temp_dir=cfg.temp_dir,
                    clip_index=idx,
                )

            _notify(
                progress_callback,
                f"Merender klip {idx}/{len(selected_candidates)}: {candidate.title} "
                f"({candidate.start_seconds:.1f}s - {candidate.end_seconds:.1f}s)...",
            )
            rendered_clip = cut_single_clip(
                source_video,
                candidate,
                output_path,
                cfg,
                start_override=cut_start,
                end_override=cut_end,
                video_filter=video_filter,
                filter_complex=filter_complex,
                map_video_label=map_label,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
            )
            save_caption_sidecar(rendered_clip.output_path, rendered_clip.candidate)
            rendered_clips.append(rendered_clip)
        finally:
            for tmp in (temp_section, temp_ass):
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    _notify(
        progress_callback,
        f"Selesai merender {len(rendered_clips)} klip ke `{cfg.outputs_dir.name}/`.",
    )
    return PipelineResult(
        source=manifest.source,
        transcript_path=manifest.transcript_path,
        manifest_path=manifest_path,
        clips=rendered_clips,
    )


def run_pipeline(
    source_input: str,
    source_type: SourceType,
    settings: Settings | None = None,
    *,
    render_options: RenderOptions | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Convenience wrapper running Stage 1 (Discover) + Stage 2 (Render)."""
    cfg = settings or Settings.load()
    manifest, manifest_path = discover_clips(
        source_input,
        source_type,
        cfg,
        progress_callback=progress_callback,
    )
    return render_manifest(
        manifest,
        cfg,
        manifest_path=manifest_path,
        render_options=render_options,
        progress_callback=progress_callback,
    )
