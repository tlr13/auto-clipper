"""End-to-end Auto Clipper pipeline with audio-first discovery & manifest-first studio rendering."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.analyze import refine_clips, select_clips
from auto_clipper.audio_snap import snap_clip_edges_to_audio_pause
from auto_clipper.captions_yt import fetch_youtube_captions
from auto_clipper.config import Settings
from auto_clipper.cutter import (
    concat_clips_to_compilation,
    cut_clips,
    cut_single_clip,
    ensure_ffmpeg_available,
    sanitize_filename,
)
from auto_clipper.encoders import resolve_video_encoder
from auto_clipper.excitement import analyze_audio_excitement
from auto_clipper.face_track import detect_facecam_region, track_face_crop_expression
from auto_clipper.gdrive import ingest_google_drive, is_google_drive_url
from auto_clipper.ingest import (
    _find_cached_video,
    download_video_section,
    ingest_local_file,
    ingest_youtube,
)
from auto_clipper.models import (
    ClipManifest,
    FailedClipRender,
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
    """Stage 1 (Discover): audio-first/GDrive/local ingest -> captions/Whisper -> excitement."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()
    cookies_file = cfg.resolve_cookies_file()

    active_mix: MomentMix = moment_mix or (
        cfg.default_moment_mix  # type: ignore[assignment]
        if cfg.default_moment_mix in {"balanced", "action", "dialogue"}
        else "balanced"
    )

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
    elif effective_source_type == "youtube":
        source = ingest_youtube(
            source_input,
            cfg.inputs_dir,
            audio_only=cfg.audio_first_youtube,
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
        if effective_source_type == "youtube" and cfg.prefer_youtube_captions:
            transcript = fetch_youtube_captions(
                source_input,
                cfg.temp_dir,
                video_id=source.video_id,
                ffmpeg_bin=cfg.ffmpeg_bin,
                cookies_file=cookies_file,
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

    # Pass 2A + 2B: Optional Global Rank & Boundary Polish (safe-by-construction)
    if cfg.enable_multi_pass_refinement and raw_candidates:
        raw_candidates = refine_clips(
            raw_candidates,
            transcript,
            cfg,
            max_clips=target_max,
            min_duration_seconds=min_dur,
            max_duration_seconds=max_dur,
            moment_mix=active_mix,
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


def _options_require_studio_engine(options: RenderOptions) -> bool:
    """Return True if any Studio visual/audio/tracking/packaging feature is enabled."""
    return (
        options.layout != "original"
        or options.caption_style != "none"
        or options.show_opening_hook
        or options.watermark_enabled
        or options.bgm_enabled
        or options.hook_sfx_enabled
        or abs(options.original_audio_volume - 1.0) > 0.01
        or options.enable_face_tracking
        or options.enable_audio_pause_snap
        or options.hardware_encoder != "auto"
        or options.render_mode == "merged"
        or bool(options.file_name_prefix.strip())
        or bool(options.file_name_suffix.strip())
    )


def render_manifest(
    manifest: ClipManifest,
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
    render_options: RenderOptions | None = None,
    clip_indices: list[int] | None = None,
    continue_on_error: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Stage 2 (Render): cut approved clips with Studio FX, face tracking, audio mix, & retry."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()
    cookies_file = cfg.resolve_cookies_file()

    if manifest_path is not None:
        save_manifest(manifest, manifest_path)

    if clip_indices is not None:
        idx_set = set(clip_indices)
        selected_pairs = [
            (i, clip) for i, clip in enumerate(manifest.candidates) if i in idx_set
        ]
    else:
        selected_pairs = [
            (i, clip) for i, clip in enumerate(manifest.candidates) if clip.selected
        ]

    if not selected_pairs:
        return PipelineResult(
            source=manifest.source,
            transcript_path=manifest.transcript_path,
            manifest_path=manifest_path,
            clips=[],
        )

    options = render_options or RenderOptions()
    has_advanced_fx = _options_require_studio_engine(options)

    # Fast path for standard full-video cutting without Studio FX or partial selection
    if not manifest.source.is_audio_only and not has_advanced_fx and clip_indices is None:
        rendered_clips = cut_clips(
            manifest.source.local_path,
            [c for _, c in selected_pairs],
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

    ffmpeg_exe = ensure_ffmpeg_available(cfg)
    encoder_spec = resolve_video_encoder(
        ffmpeg_exe,
        preference=options.hardware_encoder,
        prefer_hardware=cfg.use_hardware_encoder,
    )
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
    fonts_dir = cfg.resolve_fonts_dir()
    yunet_model = cfg.resolve_yunet_model()

    rendered_clips: list[RenderedClip] = []
    failed_clips: list[FailedClipRender] = []

    cached_full_video = (
        _find_cached_video(cfg.inputs_dir, stem)
        if manifest.source.is_audio_only
        else None
    )
    full_fallback_path: Path | None = cached_full_video

    prefix_part = (
        f"{sanitize_filename(options.file_name_prefix, max_length=24)}_"
        if options.file_name_prefix.strip()
        else ""
    )
    suffix_part = (
        f"_{sanitize_filename(options.file_name_suffix, max_length=24)}"
        if options.file_name_suffix.strip()
        else ""
    )

    for order_idx, (cand_idx, candidate) in enumerate(selected_pairs, start=1):
        slug = sanitize_filename(candidate.title)
        layout_suffix = f"_{options.layout}" if options.layout != "original" else ""
        output_path = (
            cfg.outputs_dir
            / f"{prefix_part}{stem}_clip{cand_idx + 1:02d}_{slug}{layout_suffix}{suffix_part}.mp4"
        )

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
                        section_stem=f"{stem}_sec{cand_idx + 1:02d}",
                        video_duration=manifest.source.duration_seconds,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                        cookies_file=cookies_file,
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
                            cookies_file=cookies_file,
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

            # Acoustic pause snapping on the exact video slice before render
            active_candidate = candidate
            if options.enable_audio_pause_snap:
                snapped_start, snapped_end = snap_clip_edges_to_audio_pause(
                    source_video,
                    cut_start,
                    cut_end,
                    ffmpeg_bin=ffmpeg_exe,
                )
                delta_start = snapped_start - cut_start
                delta_end = cut_end - snapped_end
                if delta_start > 0.0 or delta_end > 0.0:
                    cut_start = snapped_start
                    cut_end = snapped_end
                    active_candidate = candidate.model_copy(
                        update={
                            "start_seconds": round(candidate.start_seconds + delta_start, 3),
                            "end_seconds": round(candidate.end_seconds - delta_end, 3),
                        }
                    )

            # Dynamic YuNet ONNX Face-Tracking & Auto Facecam detection
            dynamic_crop_x: str | None = None
            custom_facecam_crop: str | None = None
            if (
                options.enable_face_tracking
                and options.crop_x_percent is None
                and options.layout in {"vertical_crop", "square_crop"}
            ):
                _notify(
                    progress_callback,
                    f"Melacak wajah pembicara (YuNet ONNX) untuk klip #{cand_idx + 1}...",
                )
                dynamic_crop_x = track_face_crop_expression(
                    source_video,
                    cut_start,
                    cut_end,
                    yunet_model_path=yunet_model,
                )

            if options.layout == "vertical_split" and options.facecam_position == "auto":
                _notify(
                    progress_callback,
                    f"Mendeteksi posisi facecam otomatis (YuNet) untuk klip #{cand_idx + 1}...",
                )
                detected_box = detect_facecam_region(
                    source_video,
                    cut_start,
                    cut_end,
                    yunet_model_path=yunet_model,
                )
                if detected_box is not None:
                    custom_facecam_crop = detected_box.to_ffmpeg_crop()

            video_filter: str | None = None
            filter_complex: str | None = None
            audio_filter: str | None = None
            extra_inputs: list[tuple[list[str], Path]] = []
            map_video_label = "[vout]"
            map_audio_label: str | None = None

            if has_advanced_fx:
                from auto_clipper.styling import build_render_plan

                plan = build_render_plan(
                    candidate=active_candidate,
                    options=options,
                    transcript=transcript,
                    temp_dir=cfg.temp_dir,
                    clip_index=cand_idx + 1,
                    fonts_dir=fonts_dir,
                    dynamic_crop_x_expr=dynamic_crop_x,
                    custom_facecam_crop=custom_facecam_crop,
                    audio_loudnorm=cfg.audio_loudnorm,
                )
                filter_complex = plan.filter_complex
                video_filter = plan.video_filter
                audio_filter = plan.audio_filter
                extra_inputs = plan.extra_inputs
                map_video_label = plan.map_video_label
                map_audio_label = plan.map_audio_label
                temp_ass = plan.ass_path

            _notify(
                progress_callback,
                f"Merender klip {order_idx}/{len(selected_pairs)}: {active_candidate.title} "
                f"({active_candidate.start_seconds:.1f}s - {active_candidate.end_seconds:.1f}s)...",
            )
            rendered_clip = cut_single_clip(
                source_video,
                active_candidate,
                output_path,
                cfg,
                start_override=cut_start,
                end_override=cut_end,
                video_filter=video_filter,
                filter_complex=filter_complex,
                audio_filter=audio_filter,
                extra_inputs=extra_inputs,
                map_video_label=map_video_label,
                map_audio_label=map_audio_label,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
                candidate_index=cand_idx,
            )
            save_caption_sidecar(rendered_clip.output_path, rendered_clip.candidate)
            rendered_clips.append(rendered_clip)
        except Exception as exc:
            if not continue_on_error:
                raise
            _notify(
                progress_callback,
                f"Klip #{cand_idx + 1} ('{candidate.title}') gagal dirender: {exc}",
            )
            failed_clips.append(
                FailedClipRender(
                    candidate_index=cand_idx,
                    title=candidate.title,
                    error=str(exc),
                )
            )
        finally:
            for tmp in (temp_section, temp_ass):
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    compilation_path: Path | None = None
    if options.render_mode == "merged" and len(rendered_clips) >= 2:
        comp_slug = sanitize_filename(options.compilation_title or f"{stem}_compilation")
        comp_target = cfg.outputs_dir / f"{prefix_part}{comp_slug}{suffix_part}.mp4"
        compilation_path = concat_clips_to_compilation(
            [rc.output_path for rc in rendered_clips],
            comp_target,
            cfg,
            temp_dir=cfg.temp_dir,
            ffmpeg_exe=ffmpeg_exe,
            encoder_args=encoder_spec.ffmpeg_args,
            progress_callback=progress_callback,
        )

    _notify(
        progress_callback,
        f"Selesai merender {len(rendered_clips)} klip ke `{cfg.outputs_dir.name}/`"
        + (f" ({len(failed_clips)} gagal)." if failed_clips else "."),
    )
    return PipelineResult(
        source=manifest.source,
        transcript_path=manifest.transcript_path,
        manifest_path=manifest_path,
        clips=rendered_clips,
        failed_clips=failed_clips,
        compilation_path=compilation_path,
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
