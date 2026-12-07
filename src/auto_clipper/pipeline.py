"""End-to-end Auto Clipper pipeline with manifest-first two-stage execution."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_clipper.analyze import select_clips
from auto_clipper.config import Settings
from auto_clipper.cutter import cut_clips
from auto_clipper.ingest import ingest_local_file, ingest_youtube
from auto_clipper.models import ClipManifest, PipelineResult, SourceType, Transcript
from auto_clipper.postprocess import deduplicate_and_rank_clips, snap_and_pad_clip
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
    min_clip_seconds: int | None = None,
    max_clip_seconds: int | None = None,
    max_clips: int | None = None,
    gemini_client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[ClipManifest, Path]:
    """Stage 1 (Discover): ingest -> transcribe (cached) -> analyze -> postprocess -> manifest."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    if source_type == "youtube":
        source = ingest_youtube(
            source_input,
            cfg.inputs_dir,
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

    transcript_path = cfg.transcripts_dir / f"{source.local_path.stem}.json"
    if transcript_path.is_file() and not force_retranscribe:
        _notify(progress_callback, f"Memuat transkrip dari cache: {transcript_path.name}")
        transcript = Transcript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    else:
        transcript = transcribe_video(
            source.local_path,
            cfg,
            progress_callback=progress_callback,
        )
        transcript_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    min_dur = min_clip_seconds or cfg.default_min_clip_seconds
    max_dur = max_clip_seconds or cfg.default_max_clip_seconds
    target_max = max_clips or cfg.default_max_clips

    raw_candidates = select_clips(
        transcript,
        cfg,
        video_source=source,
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
    )

    manifest = ClipManifest(
        source=source,
        transcript_path=transcript_path,
        candidates=final_candidates,
    )
    manifest_path = cfg.manifests_dir / f"{source.local_path.stem}.manifest.json"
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
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Stage 2 (Render): cut only approved/selected clips from a `ClipManifest`."""
    cfg = settings or Settings.load()
    cfg.ensure_directories()

    if manifest_path is not None:
        save_manifest(manifest, manifest_path)

    selected_candidates = [clip for clip in manifest.candidates if clip.selected]
    rendered_clips = cut_clips(
        manifest.source.local_path,
        selected_candidates,
        cfg.outputs_dir,
        cfg,
        progress_callback=progress_callback,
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
        progress_callback=progress_callback,
    )
