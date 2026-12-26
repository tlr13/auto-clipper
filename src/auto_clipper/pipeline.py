"""End-to-end Auto Clipper pipeline with audio-first discovery & manifest-first studio rendering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from auto_clipper.align import align_transcript_to_audio, transcribe_clip_slice_stable
from auto_clipper.analyze import refine_clips, select_clips, select_clips_local_heuristic
from auto_clipper.audio_ai import (
    generate_clip_metadata_from_audio,
    transcribe_clip_with_gemini_audio,
)
from auto_clipper.audio_snap import read_clip_rms_frames, snap_clip_edges_to_audio_pause
from auto_clipper.captions_yt import fetch_youtube_captions
from auto_clipper.config import Settings
from auto_clipper.cutter import (
    apply_outro_sfx_to_video,
    concat_clips_to_compilation,
    cut_clips,
    cut_single_clip,
    ensure_ffmpeg_available,
    sanitize_filename,
)
from auto_clipper.diagnostics import resolve_render_output_dir
from auto_clipper.editorial import (
    generate_editorial_commentary,
    probe_audio_duration,
    select_teaser_window,
    synthesize_commentary_audio,
)
from auto_clipper.encoders import resolve_video_encoder
from auto_clipper.excitement import analyze_audio_excitement
from auto_clipper.face_track import (
    classify_clip_framing,
    detect_facecam_region,
    track_face_crop_expression,
)
from auto_clipper.gdrive import ingest_google_drive, is_google_drive_url
from auto_clipper.grade import resolve_video_pre_filter
from auto_clipper.ingest import (
    _find_cached_video,
    download_video_section,
    ingest_local_file,
    ingest_youtube,
)
from auto_clipper.manual import auto_fill_clip_title_from_media, merge_transcript_segments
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
from auto_clipper.pacing import (
    KeepSegment,
    compute_tight_keep_segments,
    remap_transcript_for_keep_segments,
)
from auto_clipper.postprocess import deduplicate_and_rank_clips, snap_and_pad_clip
from auto_clipper.qc import apply_two_pass_loudnorm
from auto_clipper.social import save_caption_sidecar
from auto_clipper.story import render_narrated_story
from auto_clipper.subtitles import extract_clip_segments, save_srt_sidecar
from auto_clipper.transcribe import (
    transcribe_clip_slice,
    transcribe_video,
    transcribe_with_groq_whisper,
)
from auto_clipper.translate import translate_clip_transcript

ProgressCallback = Callable[[str], None]
MAX_AUTO_FULL_FALLBACK_SECONDS = 1200.0  # Never auto-download full VODs longer than 20 minutes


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
    focus_prompt: str = "",
    use_local_heuristic: bool = False,
    use_groq_whisper: bool = False,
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

        if transcript is None and use_groq_whisper and cfg.groq_api_key:
            try:
                transcript = transcribe_with_groq_whisper(
                    source.local_path,
                    cfg,
                    progress_callback=progress_callback,
                )
                source = source.model_copy(update={"transcript_source": "groq_whisper"})
            except Exception as groq_exc:
                _notify(
                    progress_callback,
                    f"Groq Whisper gagal ({groq_exc}), beralih ke Whisper lokal...",
                )
                transcript = None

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

    if use_local_heuristic:
        raw_candidates = select_clips_local_heuristic(
            transcript,
            video_source=source,
            moment_mix=active_mix,
            min_duration_seconds=min_dur,
            max_duration_seconds=max_dur,
            max_clips=target_max,
            focus_prompt=focus_prompt,
            progress_callback=progress_callback,
        )
    else:
        raw_candidates = select_clips(
            transcript,
            cfg,
            video_source=source,
            moment_mix=active_mix,
            max_clips=target_max,
            min_duration_seconds=min_dur,
            max_duration_seconds=max_dur,
            focus_prompt=focus_prompt,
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
                focus_prompt=focus_prompt,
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
        or options.show_source_badge
        or options.isolate_render_subfolders
        or options.bgm_enabled
        or options.hook_sfx_enabled
        or options.outro_sfx_enabled
        or abs(options.original_audio_volume - 1.0) > 0.01
        or options.enable_face_tracking
        or options.enable_audio_pause_snap
        or options.transformative_mode
        or options.voiceover_source != "none"
        or options.enable_dynamic_zoom
        or options.show_progress_bar
        or options.show_editorial_badge
        or options.color_grade != "none"
        or options.enable_dead_air_cut
        or options.two_pass_loudnorm
        or options.hardware_encoder != "auto"
        or options.render_mode in {"merged", "narrated_story"}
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
    if options.render_mode == "narrated_story" and not options.story_keep_separate_clips:
        story_path, story_dur, final_manifest = render_narrated_story(
            manifest,
            cfg,
            manifest_path=manifest_path,
            render_options=options,
            clip_indices=[i for i, _ in selected_pairs],
            progress_callback=progress_callback,
        )
        return PipelineResult(
            source=final_manifest.source,
            transcript_path=final_manifest.transcript_path,
            manifest_path=manifest_path,
            manifest=final_manifest,
            clips=[],
            story_path=story_path,
            story_duration_seconds=story_dur,
        )

    has_advanced_fx = _options_require_studio_engine(options)
    has_pending_auto_titles = any(c.needs_auto_title for _, c in selected_pairs)

    # Fast path for standard full-video cutting without Studio FX, auto-titling, or partial select
    if (
        not manifest.source.is_audio_only
        and not has_advanced_fx
        and not has_pending_auto_titles
        and clip_indices is None
    ):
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
            manifest=manifest,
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
    if (
        options.caption_style != "none"
        or options.enable_dead_air_cut
        or has_pending_auto_titles
    ) and manifest.transcript_path.is_file():
        transcript = Transcript.model_validate_json(
            manifest.transcript_path.read_text(encoding="utf-8")
        )

    stem = manifest.source.video_id or manifest.source.local_path.stem
    fonts_dir = cfg.resolve_fonts_dir()
    yunet_model = cfg.resolve_yunet_model()

    rendered_clips: list[RenderedClip] = []
    failed_clips: list[FailedClipRender] = []
    updated_candidates = list(manifest.candidates)
    manifest_mutated = False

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
    render_outputs_dir = resolve_render_output_dir(
        cfg.outputs_dir,
        manifest.source.title,
        isolate_subfolders=options.isolate_render_subfolders,
    )
    has_valid_outro_sfx = (
        options.outro_sfx_enabled
        and options.outro_sfx_path is not None
        and options.outro_sfx_path.is_file()
        and options.outro_sfx_volume > 0.0
    )
    defer_outro_to_compilation = (
        options.render_mode == "merged"
        and len(selected_pairs) >= 2
        and has_valid_outro_sfx
    )
    outro_sfx_dur: float | None = None
    if (
        has_valid_outro_sfx
        and options.outro_sfx_path is not None
        and not defer_outro_to_compilation
    ):
        outro_sfx_dur = probe_audio_duration(
            options.outro_sfx_path,
            ffprobe_bin=cfg.resolve_ffprobe_bin(),
        )

    for order_idx, (cand_idx, candidate) in enumerate(selected_pairs, start=1):
        slug = sanitize_filename(candidate.title)
        layout_suffix = f"_{options.layout}" if options.layout != "original" else ""
        output_path = (
            render_outputs_dir
            / f"{prefix_part}{stem}_clip{cand_idx + 1:02d}_{slug}{layout_suffix}{suffix_part}.mp4"
        )

        temp_section: Path | None = None
        temp_ass: Path | None = None
        temp_hook_banner: Path | None = None
        temp_source_badge: Path | None = None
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
                except Exception as partial_exc:
                    video_dur = manifest.source.duration_seconds
                    is_short_video = (
                        video_dur is not None and 0 < video_dur <= MAX_AUTO_FULL_FALLBACK_SECONDS
                    )
                    if not (options.allow_full_video_fallback or is_short_video):
                        dur_hint = (
                            f"{video_dur / 60.0:.0f} menit"
                            if video_dur is not None
                            else "panjang"
                        )
                        raise RuntimeError(
                            f"Unduh potongan parsial gagal ({partial_exc}). "
                            f"Karena durasi video {dur_hint} (> 20 menit), unduh video penuh "
                            "dibatalkan otomatis agar tidak memakan kuota ber-GB. "
                            "Solusi: isi YouTube Cookies di sidebar lalu klik 'Retry Klip Gagal', "
                            "atau centang 'Izinkan fallback unduh video penuh' di Tab Batch."
                        ) from partial_exc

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

            # Dynamic YuNet ONNX Face-Tracking, AUTO AI Smart Reframe, & Auto Facecam detection
            effective_layout = options.layout
            dynamic_crop_x: str | None = None
            custom_facecam_crop: str | None = None
            dual_split_crops: tuple[str, str] | None = None

            if options.layout == "auto_ai":
                _notify(
                    progress_callback,
                    f"Menganalisis komposisi wajah (AUTO AI Smart Reframe) klip #{cand_idx + 1}...",
                )
                decision = classify_clip_framing(
                    source_video,
                    cut_start,
                    cut_end,
                    yunet_model_path=yunet_model,
                )
                if decision.mode == "dual_split" and decision.top_crop_expr:
                    effective_layout = "vertical_dual_split"
                    dual_split_crops = (
                        decision.top_crop_expr,
                        decision.bottom_crop_expr or "crop=iw*0.48:ih:iw*0.52:0",
                    )
                elif decision.mode == "single_face":
                    effective_layout = "vertical_crop"
                    dynamic_crop_x = decision.crop_x_expr
                else:
                    effective_layout = "vertical_blur"
                _notify(
                    progress_callback,
                    f"AUTO AI memilih framing `{effective_layout}` untuk klip #{cand_idx + 1}.",
                )
            elif (
                options.enable_face_tracking
                and options.crop_x_percent is None
                and options.layout in {"vertical_crop", "portrait_crop", "square_crop"}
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
            output_duration_override: float | None = None
            dead_air_removed = 0.0
            keep_segments: list[KeepSegment] | None = None
            video_pre_filter = ""

            clip_transcript = transcript
            gemini_translated_already = False
            used_subtitle_override = False
            used_stable_ts_direct = False

            if has_advanced_fx:
                if active_candidate.subtitle_override:
                    # Zero-token re-burn: reuse exact user-edited or saved clip subtitles
                    clip_transcript = Transcript(
                        language="auto",
                        segments=active_candidate.subtitle_override,
                    )
                    used_subtitle_override = True
                    _notify(
                        progress_callback,
                        f"Memakai subtitle tersimpan/editan klip #{cand_idx + 1} (0 token AI).",
                    )
                elif options.caption_style != "none" and options.subtitle_source == "gemini_audio":
                    try:
                        if active_candidate.needs_auto_title:
                            meta, gemini_clip_tr = generate_clip_metadata_from_audio(
                                source_video,
                                cut_start,
                                cut_end,
                                cfg,
                                source_title=manifest.source.title,
                                creator_name=manifest.source.channel_name or "",
                                safe_mode=cfg.safe_social_captions,
                                include_transcript=True,
                                include_english_translation=(
                                    options.subtitle_translation != "none"
                                    and options.subtitle_target_language == "en"
                                ),
                                time_offset_seconds=active_candidate.start_seconds,
                                fallback_title=active_candidate.title,
                                ffmpeg_bin=ffmpeg_exe,
                                progress_callback=progress_callback,
                            )
                            active_candidate = active_candidate.model_copy(
                                update={
                                    "title": meta.title or active_candidate.title,
                                    "hook_line": active_candidate.hook_line.strip()
                                    or meta.hook_line,
                                    "reason": meta.reason or active_candidate.reason,
                                    "needs_auto_title": False,
                                }
                            )
                        else:
                            gemini_clip_tr = transcribe_clip_with_gemini_audio(
                                source_video,
                                cut_start,
                                cut_end,
                                cfg,
                                time_offset_seconds=active_candidate.start_seconds,
                                include_english_translation=(
                                    options.subtitle_translation != "none"
                                    and options.subtitle_target_language == "en"
                                ),
                                ffmpeg_bin=ffmpeg_exe,
                                progress_callback=progress_callback,
                            )
                        if gemini_clip_tr.segments:
                            clip_transcript = gemini_clip_tr
                            gemini_translated_already = (
                                options.subtitle_translation != "none"
                                and options.subtitle_target_language == "en"
                            )
                    except Exception as gem_exc:
                        _notify(
                            progress_callback,
                            f"Gemini Audio gagal ({gem_exc}), beralih ke Whisper lokal...",
                        )
                        try:
                            whisper_clip_tr = (
                                transcribe_clip_slice_stable(
                                    source_video,
                                    cut_start,
                                    cut_end,
                                    cfg,
                                    time_offset_seconds=active_candidate.start_seconds,
                                    ffmpeg_bin=ffmpeg_exe,
                                    progress_callback=progress_callback,
                                )
                                if options.enable_word_alignment
                                else transcribe_clip_slice(
                                    source_video,
                                    cut_start,
                                    cut_end,
                                    cfg,
                                    time_offset_seconds=active_candidate.start_seconds,
                                    ffmpeg_bin=ffmpeg_exe,
                                    progress_callback=progress_callback,
                                )
                            )
                            if whisper_clip_tr.segments:
                                clip_transcript = whisper_clip_tr
                                used_stable_ts_direct = options.enable_word_alignment
                        except Exception:
                            pass
                elif (
                    options.caption_style != "none"
                    and options.subtitle_source == "groq_whisper"
                    and cfg.groq_api_key
                ):
                    try:
                        groq_clip_tr = transcribe_with_groq_whisper(
                            source_video,
                            cfg,
                            start_seconds=cut_start,
                            end_seconds=cut_end,
                            time_offset_seconds=active_candidate.start_seconds,
                            ffmpeg_bin=ffmpeg_exe,
                            progress_callback=progress_callback,
                        )
                        if groq_clip_tr.segments:
                            clip_transcript = groq_clip_tr
                    except Exception as groq_exc:
                        _notify(
                            progress_callback,
                            f"Groq Whisper gagal ({groq_exc}), beralih ke Whisper lokal...",
                        )
                        try:
                            whisper_clip_tr = (
                                transcribe_clip_slice_stable(
                                    source_video,
                                    cut_start,
                                    cut_end,
                                    cfg,
                                    time_offset_seconds=active_candidate.start_seconds,
                                    ffmpeg_bin=ffmpeg_exe,
                                    progress_callback=progress_callback,
                                )
                                if options.enable_word_alignment
                                else transcribe_clip_slice(
                                    source_video,
                                    cut_start,
                                    cut_end,
                                    cfg,
                                    time_offset_seconds=active_candidate.start_seconds,
                                    ffmpeg_bin=ffmpeg_exe,
                                    progress_callback=progress_callback,
                                )
                            )
                            if whisper_clip_tr.segments:
                                clip_transcript = whisper_clip_tr
                                used_stable_ts_direct = options.enable_word_alignment
                        except Exception:
                            pass
                elif options.caption_style != "none" and options.subtitle_source == "whisper":
                    try:
                        whisper_clip_tr = (
                            transcribe_clip_slice_stable(
                                source_video,
                                cut_start,
                                cut_end,
                                cfg,
                                time_offset_seconds=active_candidate.start_seconds,
                                ffmpeg_bin=ffmpeg_exe,
                                progress_callback=progress_callback,
                            )
                            if options.enable_word_alignment
                            else transcribe_clip_slice(
                                source_video,
                                cut_start,
                                cut_end,
                                cfg,
                                time_offset_seconds=active_candidate.start_seconds,
                                ffmpeg_bin=ffmpeg_exe,
                                progress_callback=progress_callback,
                            )
                        )
                        if whisper_clip_tr.segments:
                            clip_transcript = whisper_clip_tr
                            used_stable_ts_direct = options.enable_word_alignment
                    except Exception:
                        pass

            if active_candidate.needs_auto_title:
                try:
                    active_candidate, auto_tr = auto_fill_clip_title_from_media(
                        active_candidate,
                        source_video,
                        cut_start,
                        cut_end,
                        cfg,
                        source_title=manifest.source.title,
                        creator_name=manifest.source.channel_name or "",
                        existing_transcript=clip_transcript,
                        safe_mode=cfg.safe_social_captions,
                        include_transcript=clip_transcript is None,
                        include_english_translation=False,
                        ffmpeg_bin=ffmpeg_exe,
                        progress_callback=progress_callback,
                    )
                    if clip_transcript is None and auto_tr is not None and auto_tr.segments:
                        clip_transcript = auto_tr
                except Exception as title_exc:
                    _notify(
                        progress_callback,
                        f"Auto-judul klip #{cand_idx + 1} dilewati ({title_exc}).",
                    )

            if active_candidate.title != candidate.title or (
                candidate.needs_auto_title and not active_candidate.needs_auto_title
            ):
                slug = sanitize_filename(active_candidate.title)
                out_name = (
                    f"{prefix_part}{stem}_clip{cand_idx + 1:02d}_"
                    f"{slug}{layout_suffix}{suffix_part}.mp4"
                )
                output_path = render_outputs_dir / out_name
                updated_candidates[cand_idx] = active_candidate
                manifest_mutated = True
                if clip_transcript is not None and clip_transcript.segments:
                    try:
                        merge_transcript_segments(manifest.transcript_path, clip_transcript)
                    except Exception:
                        pass

            if has_advanced_fx:
                from auto_clipper.styling import build_render_plan

                if (
                    options.caption_style != "none"
                    and options.enable_word_alignment
                    and not used_stable_ts_direct
                    and clip_transcript is not None
                    and clip_transcript.segments
                ):
                    try:
                        clip_transcript = align_transcript_to_audio(
                            clip_transcript,
                            source_video,
                            cut_start,
                            cut_end,
                            cfg,
                            time_offset_seconds=active_candidate.start_seconds,
                            ffmpeg_bin=ffmpeg_exe,
                            progress_callback=progress_callback,
                        )
                    except Exception as align_exc:
                        _notify(
                            progress_callback,
                            f"Alignment stable-ts dilewati ({align_exc}), memakai timing bawaan.",
                        )

                if (
                    options.caption_style != "none"
                    and options.subtitle_translation != "none"
                    and clip_transcript is not None
                    and not gemini_translated_already
                ):
                    try:
                        clip_transcript = translate_clip_transcript(
                            clip_transcript,
                            cfg,
                            target_language=options.subtitle_target_language,
                            clip_start=active_candidate.start_seconds,
                            clip_end=active_candidate.end_seconds,
                            media_path=source_video,
                            cut_start=cut_start,
                            cut_end=cut_end,
                            time_offset_seconds=active_candidate.start_seconds,
                            ffmpeg_bin=ffmpeg_exe,
                            progress_callback=progress_callback,
                        )
                    except Exception:
                        pass

                # Persist exact pre-cut segments on manifest so user can inspect/fix & re-burn later
                srt_segments_snapshot = (
                    extract_clip_segments(
                        clip_transcript,
                        active_candidate.start_seconds,
                        active_candidate.end_seconds,
                    )
                    if clip_transcript is not None
                    else []
                )
                if (
                    not used_subtitle_override
                    and srt_segments_snapshot
                    and active_candidate.subtitle_override is None
                ):
                    active_candidate = active_candidate.model_copy(
                        update={"subtitle_override": srt_segments_snapshot}
                    )
                    updated_candidates[cand_idx] = active_candidate
                    manifest_mutated = True

                # Auto HDR->SDR tone mapping & per-clip data-driven color grading (video-use)
                if options.color_grade != "none" or options.auto_hdr_tonemap:
                    video_pre_filter = resolve_video_pre_filter(
                        source_video,
                        cut_start,
                        max(0.2, cut_end - cut_start),
                        color_grade=options.color_grade,
                        auto_hdr_tonemap=options.auto_hdr_tonemap,
                        ffmpeg_bin=ffmpeg_exe,
                        ffprobe_bin=cfg.resolve_ffprobe_bin(),
                    )
                    if video_pre_filter:
                        grade_label = (
                            f"color grade `{options.color_grade}`"
                            if options.color_grade != "none"
                            else "HDR->SDR tonemap"
                        )
                        _notify(
                            progress_callback,
                            f"Menerapkan {grade_label} untuk klip #{cand_idx + 1}...",
                        )

                # Tight dead-air & filler jump-cuts + output-timeline subtitle remap (video-use)
                effective_clip_end = active_candidate.end_seconds
                if options.enable_dead_air_cut and clip_transcript is not None:
                    clip_rms = read_clip_rms_frames(
                        source_video,
                        cut_start,
                        cut_end,
                        ffmpeg_bin=ffmpeg_exe,
                    )
                    computed_segs, removed_s = compute_tight_keep_segments(
                        clip_transcript,
                        active_candidate.start_seconds,
                        active_candidate.end_seconds,
                        min_silence_gap=options.dead_air_threshold_seconds,
                        remove_fillers=options.remove_filler_words,
                        rms_frames=clip_rms or None,
                    )
                    if removed_s > 0.0:
                        keep_segments = computed_segs
                        dead_air_removed = removed_s
                        clip_transcript = remap_transcript_for_keep_segments(
                            clip_transcript,
                            active_candidate.start_seconds,
                            computed_segs,
                        )
                        effective_clip_end = round(
                            active_candidate.start_seconds
                            + sum(seg.duration for seg in computed_segs),
                            3,
                        )
                        _notify(
                            progress_callback,
                            f"Jump-cut hening klip #{cand_idx + 1}: "
                            f"memangkas {removed_s:.2f} dtk jeda hening "
                            f"({len(computed_segs)} segmen padat).",
                        )

                intro_vo_path: Path | None = None
                intro_vo_duration = 0.0
                intro_commentary_text = ""
                teaser_start_rel = 0.0
                editorial_badge_text = options.editorial_badge_text.strip()

                if active_candidate.editorial_commentary is not None:
                    intro_commentary_text = (
                        active_candidate.editorial_commentary.intro_script.strip()
                    )
                    if not editorial_badge_text:
                        editorial_badge_text = (
                            active_candidate.editorial_commentary.context_badge.strip()
                        )

                if options.voiceover_source == "ai_tts":
                    if not intro_commentary_text:
                        try:
                            temp_manifest = manifest.model_copy(
                                update={"candidates": list(updated_candidates)}
                            )
                            temp_manifest.candidates[cand_idx] = active_candidate
                            enriched_ed = generate_editorial_commentary(
                                temp_manifest,
                                cfg,
                                only_selected=False,
                                skip_existing=False,
                                language=options.voiceover_language,
                                safe_mode=cfg.safe_social_captions,
                                clip_indices=[cand_idx],
                                progress_callback=progress_callback,
                            )
                            active_candidate = enriched_ed.candidates[cand_idx]
                            updated_candidates[cand_idx] = active_candidate
                            manifest_mutated = True
                            if active_candidate.editorial_commentary is not None:
                                intro_commentary_text = (
                                    active_candidate.editorial_commentary.intro_script.strip()
                                )
                                if not editorial_badge_text:
                                    editorial_badge_text = (
                                        active_candidate.editorial_commentary.context_badge.strip()
                                    )
                        except Exception as ed_exc:
                            _notify(
                                progress_callback,
                                f"Naskah komentar AI dilewati untuk klip #{cand_idx + 1} "
                                f"({ed_exc}).",
                            )
                    if intro_commentary_text:
                        try:
                            delivery_style = (
                                active_candidate.editorial_commentary.delivery_style
                                if active_candidate.editorial_commentary is not None
                                else "energetic, curious short-form host with crisp pacing"
                            )
                            intro_vo_path, intro_vo_duration = synthesize_commentary_audio(
                                intro_commentary_text,
                                cfg.temp_dir,
                                cfg,
                                voice=options.voiceover_voice,
                                style=delivery_style,
                                ffprobe_bin=cfg.resolve_ffprobe_bin(),
                                progress_callback=progress_callback,
                            )
                        except Exception as tts_exc:
                            _notify(
                                progress_callback,
                                f"Suara Gemini TTS gagal untuk klip #{cand_idx + 1} ({tts_exc}); "
                                "lanjut render dengan lapisan visual transformatif.",
                            )
                            intro_vo_path = None
                            intro_vo_duration = 0.0
                elif (
                    options.voiceover_source == "custom_file"
                    and options.voiceover_custom_path is not None
                    and options.voiceover_custom_path.is_file()
                ):
                    intro_vo_path = options.voiceover_custom_path
                    intro_vo_duration = probe_audio_duration(
                        intro_vo_path, ffprobe_bin=cfg.resolve_ffprobe_bin()
                    )

                if (
                    intro_vo_path is not None
                    and intro_vo_duration > 0.1
                    and options.editorial_intro_mode == "cold_open"
                ):
                    teaser_start_rel, _ = select_teaser_window(
                        clip_start=active_candidate.start_seconds,
                        clip_end=effective_clip_end,
                        desired_duration=intro_vo_duration + 0.18,
                        excitement_peaks=manifest.source.excitement_peaks,
                        heatmap=manifest.source.heatmap,
                    )

                use_two_pass_ln = options.two_pass_loudnorm and cfg.audio_loudnorm
                effective_options = (
                    options.model_copy(update={"layout": effective_layout})
                    if effective_layout != options.layout
                    else options
                )
                if defer_outro_to_compilation:
                    effective_options = effective_options.model_copy(
                        update={"outro_sfx_enabled": False}
                    )
                plan = build_render_plan(
                    candidate=active_candidate,
                    options=effective_options,
                    transcript=clip_transcript,
                    temp_dir=cfg.temp_dir,
                    clip_index=cand_idx + 1,
                    fonts_dir=fonts_dir,
                    dynamic_crop_x_expr=dynamic_crop_x,
                    custom_facecam_crop=custom_facecam_crop,
                    dual_split_crops=dual_split_crops,
                    source_channel_name=manifest.source.channel_name or "",
                    audio_loudnorm=cfg.audio_loudnorm and not use_two_pass_ln,
                    intro_vo_path=intro_vo_path,
                    intro_vo_duration=intro_vo_duration,
                    intro_commentary_text=intro_commentary_text,
                    teaser_start_rel=teaser_start_rel,
                    editorial_badge_text=editorial_badge_text,
                    video_pre_filter=video_pre_filter,
                    keep_segments=keep_segments,
                    outro_sfx_duration_seconds=outro_sfx_dur,
                )
                filter_complex = plan.filter_complex
                video_filter = plan.video_filter
                audio_filter = plan.audio_filter
                extra_inputs = plan.extra_inputs
                map_video_label = plan.map_video_label
                map_audio_label = plan.map_audio_label
                output_duration_override = plan.output_duration_seconds
                temp_ass = plan.ass_path
                temp_hook_banner = plan.hook_banner_path
                temp_source_badge = plan.source_badge_path

            _notify(
                progress_callback,
                f"Merender klip {order_idx}/{len(selected_pairs)}: {active_candidate.title} "
                f"({active_candidate.start_seconds:.1f}s - {active_candidate.end_seconds:.1f}s)...",
            )
            cut_cfg = (
                replace(cfg, audio_loudnorm=False)
                if (options.two_pass_loudnorm and cfg.audio_loudnorm)
                else cfg
            )
            rendered_clip = cut_single_clip(
                source_video,
                active_candidate,
                output_path,
                cut_cfg,
                start_override=cut_start,
                end_override=cut_end,
                video_filter=video_filter,
                filter_complex=filter_complex,
                audio_filter=audio_filter,
                extra_inputs=extra_inputs,
                map_video_label=map_video_label,
                map_audio_label=map_audio_label,
                output_duration_override=output_duration_override,
                ffmpeg_exe=ffmpeg_exe,
                encoder_args=encoder_spec.ffmpeg_args,
                candidate_index=cand_idx,
            )

            qc_updates: dict[str, Any] = {}
            if dead_air_removed > 0.0:
                qc_updates["dead_air_removed_seconds"] = dead_air_removed
            if options.two_pass_loudnorm and cfg.audio_loudnorm:
                _notify(
                    progress_callback,
                    f"Mastering 2-pass linear loudnorm (-14 LUFS) klip #{cand_idx + 1}...",
                )
                ln_metrics = apply_two_pass_loudnorm(
                    rendered_clip.output_path,
                    ffmpeg_bin=ffmpeg_exe,
                )
                if ln_metrics is not None:
                    qc_updates["loudness_lufs"] = round(ln_metrics.input_i, 2)
                    qc_updates["true_peak_dbtp"] = round(ln_metrics.input_tp, 2)
                    _notify(
                        progress_callback,
                        f"QC Audio klip #{cand_idx + 1}: "
                        f"{ln_metrics.input_i:.1f} LUFS · TP {ln_metrics.input_tp:.1f} dBTP",
                    )
            if qc_updates:
                rendered_clip = rendered_clip.model_copy(update=qc_updates)

            save_caption_sidecar(rendered_clip.output_path, rendered_clip.candidate)
            srt_source_segs = rendered_clip.candidate.subtitle_override or (
                extract_clip_segments(
                    clip_transcript,
                    active_candidate.start_seconds,
                    active_candidate.end_seconds,
                )
                if clip_transcript is not None
                else []
            )
            if srt_source_segs:
                save_srt_sidecar(
                    rendered_clip.output_path,
                    srt_source_segs,
                    clip_start=active_candidate.start_seconds,
                    translation_mode=options.subtitle_translation,
                )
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
            for tmp in (temp_section, temp_ass, temp_hook_banner, temp_source_badge):
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    compilation_path: Path | None = None
    if options.render_mode == "merged" and len(rendered_clips) >= 2:
        comp_slug = sanitize_filename(options.compilation_title or f"{stem}_compilation")
        comp_target = render_outputs_dir / f"{prefix_part}{comp_slug}{suffix_part}.mp4"
        compilation_path = concat_clips_to_compilation(
            [rc.output_path for rc in rendered_clips],
            comp_target,
            cfg,
            temp_dir=cfg.temp_dir,
            ffmpeg_exe=ffmpeg_exe,
            encoder_args=encoder_spec.ffmpeg_args,
            progress_callback=progress_callback,
        )
        if (
            defer_outro_to_compilation
            and compilation_path is not None
            and options.outro_sfx_path is not None
        ):
            apply_outro_sfx_to_video(
                compilation_path,
                options.outro_sfx_path,
                cfg,
                volume=options.outro_sfx_volume,
                mode=options.outro_sfx_mode,
                audio_loudnorm=cfg.audio_loudnorm,
                ffmpeg_exe=ffmpeg_exe,
                ffprobe_exe=cfg.resolve_ffprobe_bin(),
                encoder_args=encoder_spec.ffmpeg_args,
                progress_callback=progress_callback,
            )

    final_manifest = (
        manifest.model_copy(update={"candidates": updated_candidates})
        if manifest_mutated
        else manifest
    )
    if manifest_mutated and manifest_path is not None:
        save_manifest(final_manifest, manifest_path)

    story_path: Path | None = None
    story_dur: float | None = None
    if options.render_mode == "narrated_story":
        story_path, story_dur, final_manifest = render_narrated_story(
            final_manifest,
            cfg,
            manifest_path=manifest_path,
            render_options=options,
            clip_indices=[i for i, _ in selected_pairs],
            progress_callback=progress_callback,
        )

    _notify(
        progress_callback,
        f"Selesai merender {len(rendered_clips)} klip ke `{cfg.outputs_dir.name}/`"
        + (f" ({len(failed_clips)} gagal)." if failed_clips else "."),
    )
    return PipelineResult(
        source=final_manifest.source,
        transcript_path=final_manifest.transcript_path,
        manifest_path=manifest_path,
        manifest=final_manifest,
        clips=rendered_clips,
        failed_clips=failed_clips,
        compilation_path=compilation_path,
        story_path=story_path,
        story_duration_seconds=story_dur,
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
